// Keeps answers exact while chunks change hands (plan section 5).
//
// It remembers every committed token, so the work of a step that did not finish
// can be rolled back and the same batch run again. The scheduler sees nothing
// but a slow step.
//
// Plan week 8: moves are requested by hand. A lost node is still fatal; choosing
// new owners by itself is week 9.
#pragma once

#include "coord/cluster.h"
#include "coord/planner.h"

#include <atomic>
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
    std::vector<int> rebuilt;          // chunks
    size_t           rolled_back = 0;  // rows that some chunk had processed but that were not committed
    size_t           replayed    = 0;  // rows, summed over the rebuilt chunks
    double           load_ms = 0, rollback_ms = 0, replay_ms = 0, verify_ms = 0;
};

class Recovery {
public:
    explicit Recovery(Cluster & cluster) : cluster_(cluster) {}

    // All of these belong to the thread that drives the cluster.
    void    start(const Plan & plan);
    TopRows step(const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens);
    void    end_seq(int32_t seq);
    void    idle();

    // Any thread, after start(). Takes the given chunks away from their nodes, in
    // the middle of a step if one is running, and returns when answers continue.
    // Naming the node that already has the chunk throws away its state and
    // rebuilds it there. Throws std::invalid_argument for unknown names.
    RecoveryReport move(const std::map<uint16_t, std::string> & to);

private:
    struct Move {
        std::map<uint16_t, std::string> to;
        std::promise<RecoveryReport>    done;
    };

    template <typename F> auto guarded(F && f);  // tells waiting move() calls about a fatal error
    void           run_moves();
    RecoveryReport recover(const std::vector<std::string> & owners);
    size_t         replay(uint16_t chunk);
    void           verify(const std::map<std::string, Ack> & acks, bool rebuilt_too) const;

    Cluster &                          cluster_;
    Plan                               plan_;
    std::map<std::string, std::string> addresses_;  // by node; fixed after start()
    std::vector<ChunkState>            chunks_;
    std::vector<std::vector<int32_t>>  tokens_;     // committed tokens of each sequence

    std::mutex                         mu_;
    std::deque<Move>                   moves_;
    bool                               closed_ = false;
    std::atomic<bool>                  pending_{false};
};

}  // namespace prism
