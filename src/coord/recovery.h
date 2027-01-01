// Keeps answers exact while chunks change hands (plan section 5).
//
// It remembers every committed token, so the work of a step that did not finish
// can be rolled back and the same batch run again. The scheduler sees nothing
// but a slow step.
//
// When a node is lost, its chunks are rebuilt on the others. If they do not fit
// there, answers wait until another node joins. Once nobody has asked anything for
// a while, chunks are spread evenly again over all nodes.
#pragma once

#include "coord/cluster.h"
#include "coord/planner.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace prism {

struct RecoveryReport {
    uint64_t         epoch = 0;
    std::string      cause;            // "start", "lost", "moved" or "balanced"
    std::vector<std::string> lost;     // nodes
    int64_t          ended = 0;        // Unix time in seconds
    double           total_ms = 0;     // more than the parts if it waited for a node or had to start over
    std::vector<int> rebuilt;          // chunks
    size_t           rolled_back = 0;  // rows that some chunk had processed but that were not committed
    size_t           replayed    = 0;  // rows, summed over the rebuilt chunks
    double           load_ms = 0, rollback_ms = 0, replay_ms = 0, verify_ms = 0;
};

class Recovery {
public:
    Recovery(Cluster & cluster, const Manifest & manifest, bool balance = true) : cluster_(cluster), manifest_(manifest), balance_(balance) {}

    // All of these belong to the thread that drives the cluster.
    void    start(const Plan & plan);
    TopRows step(const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens);
    void    end_seq(int32_t seq);
    void    idle();

    // Any thread, after start(). Takes the given chunks away from their nodes, in
    // the middle of a step if one is running, and returns when answers continue.
    // Naming the node that already has the chunk throws away its state and
    // rebuilds it there. Throws std::invalid_argument for unknown names. Does not
    // check memory.
    RecoveryReport move(const std::map<uint16_t, std::string> & to);

    struct Status {
        std::string                state;  // "serving", "recovering", or "waiting" for a node
        uint64_t                   epoch = 0;
        std::vector<ChunkState>    chunks;  // no node: lost, and not placed yet
        std::vector<ChunkNeed>     needs;
        size_t                     recoveries = 0;  // not counting the start
        std::deque<RecoveryReport> latest;          // newest last, including the start
    };
    Status status() const;  // any thread

private:
    struct Move {
        std::map<uint16_t, std::string> to;
        std::promise<RecoveryReport>    done;
    };

    template <typename F> auto guarded(F && f);  // tells waiting move() calls about a fatal error
    void           run_moves();
    void           heal();  // after NodeLost: returns when the cluster is whole again
    RecoveryReport recover(const std::vector<std::string> & owners);
    size_t         replay();
    void           balance();  // after a while without answers
    void           publish(const std::string & state);
    void           record(RecoveryReport & report, const std::string & cause, std::chrono::steady_clock::time_point began);
    void           verify(const std::map<std::string, Ack> & acks, bool rebuilt_too) const;

    Cluster &                          cluster_;
    Plan                               plan_;
    const Manifest                     manifest_;
    std::vector<ChunkNeed>             needs_;
    std::vector<ChunkState>            chunks_;
    std::vector<std::vector<int32_t>>  tokens_;     // committed tokens of each sequence

    const bool                            balance_;
    std::chrono::steady_clock::time_point last_work_ = std::chrono::steady_clock::now();

    mutable std::mutex                 status_mu_;
    Status                             status_;

    std::mutex                         mu_;
    std::deque<Move>                   moves_;
    bool                               closed_ = false;
    std::atomic<bool>                  pending_{false};
};

}  // namespace prism
