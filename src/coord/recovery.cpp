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
    plan_  = plan;
    needs_ = chunk_needs(manifest_, plan);
    tokens_.assign(plan.n_seq, {});
    std::vector<std::string> owners;
    for (const auto & c : plan.chunks) {
        owners.push_back(c.node);
        chunks_.push_back({c.node, false, false});
    }
    for (const auto & n : cluster_.nodes()) {
        const uint64_t used = memory_used(n.node, owners, needs_);
        if (used > n.memory_bytes) {
            throw std::runtime_error("node " + n.node + " needs " + std::to_string(used >> 20) + " MB for its chunks, but may use only "
                                     + std::to_string(n.memory_bytes >> 20) + ": add nodes, or lower --seqs or --ctx");
        }
    }
    guarded([&] {
        try {
            recover(owners);  // nothing is valid and nothing is committed: this loads every chunk
        } catch (const NodeLost &) {
            heal();
        }
    });
}

TopRows Recovery::step(const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens) {
    return guarded([&] {
        for (;;) {
            // Both handlers roll this batch back; then it runs again.
            try {
                TopRows top = cluster_.step(refs, tokens, &pending_);
                // The logits are here, so these tokens are committed.
                for (size_t i = 0; i < refs.size(); ++i) tokens_.at(size_t(refs[i].seq)).push_back(tokens[i]);
                return top;
            } catch (const Interrupted &) {
                run_moves();
            } catch (const NodeLost &) {
                heal();
            }
        }
    });
}

void Recovery::end_seq(int32_t seq) {
    tokens_.at(size_t(seq)).clear();
    guarded([&] {
        try {
            cluster_.end_seq(seq);
        } catch (const NodeLost &) {
            heal();  // rolls the sequence back to nothing, which also ends it
        }
    });
}

void Recovery::idle() {
    guarded([&] {
        if (pending_) run_moves();
        try {
            cluster_.idle();
        } catch (const NodeLost &) {
            heal();
        }
    });
}

void Recovery::heal() {
    const auto t0      = std::chrono::steady_clock::now();
    bool       waiting = false;
    for (;;) {
        try {
            const auto lost  = cluster_.take_lost();
            const auto nodes = cluster_.nodes();
            for (auto & c : chunks_) {
                if (lost.count(c.node)) c = ChunkState{};
            }
            std::vector<std::string> owners;
            for (const auto & c : chunks_) owners.push_back(c.node);
            owners = place_chunks(owners, nodes, needs_);
            if (owners.empty()) {
                if (!waiting) log_line("the model does not fit on the remaining nodes: answers wait until another node joins");
                waiting = true;
                cluster_.idle(Millis(50));
                continue;
            }
            recover(owners);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            log_line("recovered in " + std::to_string(int(ms)) + " ms");
            return;
        } catch (const NodeLost & e) {
            log_line("starting the recovery again: " + std::string(e.what()));
        }
    }
}

RecoveryReport Recovery::move(const std::map<uint16_t, std::string> & to) {
    if (to.empty()) throw std::invalid_argument("no chunk was given");
    for (const auto & entry : to) {
        if (entry.first >= manifest_.chunks.size()) throw std::invalid_argument("there is no chunk " + std::to_string(entry.first));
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
        std::string unknown;
        const auto  nodes = cluster_.nodes();
        for (const auto & entry : to) {
            if (std::none_of(nodes.begin(), nodes.end(), [&](const NodeInfo & n) { return n.node == entry.second; })) unknown = entry.second;
        }
        if (unknown.empty()) {
            for (const auto & [chunk, node] : to) {
                owners[chunk]        = node;
                chunks_[chunk].valid = false;
            }
        }
        RecoveryReport     report;
        std::exception_ptr error;
        try {
            report = recover(owners);  // also for an unknown node: a step may have been interrupted
            if (!unknown.empty()) error = std::make_exception_ptr(std::invalid_argument("there is no node called " + unknown));
        } catch (const NodeLost &) {
            error = std::current_exception();
            heal();
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (error) moves_.front().done.set_exception(error);
        else       moves_.front().done.set_value(report);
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

// Sends everything committed to the rebuilt chunks, a batch at a time, so that
// no node ever has to hold a whole log in its network buffers.
//
// A run of rebuilt chunks on one node is fed once, at its front. Different runs
// work at the same time. Where one directly follows another, it stays one batch
// behind, because its input comes from the log the first is filling.
size_t Recovery::replay() {
    std::vector<std::vector<ReplayRequest::Rows>> batches;
    uint32_t                                      room = 0;
    size_t                                        rows = 0;
    for (size_t seq = 0; seq < tokens_.size(); ++seq) {
        for (size_t pos = 0; pos < tokens_[seq].size();) {
            if (room == 0) {
                batches.emplace_back();
                room = plan_.n_batch;
            }
            const uint32_t count = uint32_t(std::min<size_t>(room, tokens_[seq].size() - pos));
            batches.back().push_back({int32_t(seq), int32_t(pos), int32_t(count)});
            pos += count;
            room -= count;
            rows += count;
        }
    }

    struct Run {
        uint16_t front, end;
        size_t   done    = 0;  // batches
        uint64_t running = 0;  // number of the replay, 0 if none
    };
    std::vector<Run> runs;
    size_t           total = 0;
    for (size_t c = 0; c < plan_.chunks.size(); ++c) {
        if (!plan_.chunks[c].rebuild) continue;
        total += rows;
        if (!runs.empty() && runs.back().end == c && plan_.chunks[c - 1].node == plan_.chunks[c].node) ++runs.back().end;
        else runs.push_back({uint16_t(c), uint16_t(c + 1)});
    }
    for (size_t left = runs.size() * batches.size(); left > 0; --left) {
        for (size_t i = 0; i < runs.size(); ++i) {
            Run &      r       = runs[i];
            const bool follows = i > 0 && runs[i - 1].end == r.front;
            if (r.running || r.done == batches.size() || (follows && runs[i - 1].done == r.done)) continue;
            r.running = cluster_.begin_replay(r.front, batches[r.done], tokens_);
        }
        const uint64_t id = cluster_.finish_replay();
        const auto     r  = std::find_if(runs.begin(), runs.end(), [&](const Run & x) { return x.running == id; });
        r->running = 0;
        ++r->done;
    }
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
    const auto              nodes   = cluster_.nodes();
    const std::vector<bool> rebuild = chunks_to_rebuild(chunks_, owners);
    for (size_t c = 0; c < owners.size(); ++c) {
        const auto node = std::find_if(nodes.begin(), nodes.end(), [&](const NodeInfo & n) { return n.node == owners[c]; });
        // A missing owner has just died. change_plan() reports that.
        plan_.chunks[c] = {owners[c], node == nodes.end() ? "" : node->address, rebuild[c]};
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

    // REPLAY
    report.replayed  = replay();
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
