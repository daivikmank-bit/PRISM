// The coordinator's side of every worker connection (plan sections 5 and 7).
//
// Only the thread that calls the public functions changes any state. Reader
// threads just queue what arrives; heartbeats go straight to Membership.
#pragma once

#include "common/control.h"
#include "common/protocol.h"
#include "common/queue.h"
#include "common/socket.h"
#include "coord/membership.h"
#include "coord/planner.h"

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace prism {

struct ClusterConfig {
    Millis heartbeat{500};
    int    max_missed = 4;
    Millis send_timeout{10000};
    Millis load_timeout{600000};
    // A worker that hangs while its heartbeats continue is caught only by this.
    Millis step_timeout{300000};
};

// A node that has the current plan died. Every call fails this way until
// take_lost() is called; then a new plan is needed.
struct NodeLost : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// step() gave up because its caller asked it to.
struct Interrupted : std::runtime_error {
    Interrupted() : std::runtime_error("interrupted") {}
};

// For display only.
struct NodeStatus {
    NodeInfo  info;
    bool      alive = false;
    Heartbeat last;
};

class Cluster {
public:
    // `chunk_hashes` comes from the manifest; workers with other files are refused.
    Cluster(Listener & listener, std::vector<std::string> chunk_hashes, const ClusterConfig & cfg = {});
    ~Cluster();
    Cluster(const Cluster &) = delete;
    Cluster & operator=(const Cluster &) = delete;

    // Returns the nodes in order of their IDs once `count` have joined.
    std::vector<Assignment> wait_for_nodes(size_t count, Millis timeout);
    // Every node that is connected now, whether it has the plan or not.
    std::vector<NodeInfo> nodes() const;
    // Every node that ever joined. Any thread.
    std::vector<NodeStatus> status() const;
    // The nodes that died since the last call. One of them may be back already,
    // but then it has lost everything it held.
    std::set<std::string> take_lost();

    // Starts a new epoch and waits until every node has loaded its chunks. Work
    // from older epochs is abandoned. Nodes that join later are spares until the
    // next plan.
    std::map<std::string, Ack> change_plan(const Plan & plan);
    // Sends a control message to every node and waits for all the ACKs.
    std::map<std::string, Ack> ask_all(MsgType type, const std::string & body);
    // Runs one batch through the whole pipeline. Throws Interrupted if `*stop`
    // becomes true; call wake() after setting it. The batch may then have
    // reached some chunks and not others.
    TopRows step(const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens, const std::atomic<bool> * stop = nullptr);
    void    wake();  // any thread
    // Feeds committed tokens to a rebuilt chunk: from `tokens` for chunk 0, and
    // from the log of the chunk before it for the others.
    // Several replays can run at once; finish_replay() waits until any of them is
    // done and returns the number begin_replay() gave it.
    uint64_t begin_replay(uint16_t chunk, const std::vector<ReplayRequest::Rows> & rows, const std::vector<std::vector<int32_t>> & tokens);
    uint64_t finish_replay();
    // Frees a sequence on every node. Its ID can be used again afterwards.
    void end_seq(int32_t seq);

    // Notices dead and new nodes while there is nothing to run. Call it regularly.
    void idle(Millis wait = Millis(0));

    uint64_t epoch() const { return epoch_; }

private:
    struct Peer {
        explicit Peer(Fd fd) : conn(std::move(fd)) {}
        Connection        conn;
        std::atomic<bool> drop{false};  // tells the reader thread to let go
    };
    struct Event {
        std::shared_ptr<Peer> peer;  // null: only there to wake up the main thread
        bool                  closed = false;
        std::string           why;
        Message               msg;
    };
    struct Node {
        std::shared_ptr<Peer> peer;
        Hello                 hello;
    };

    void accept_loop();
    void read_loop(std::shared_ptr<Peer> peer);

    // Handles joins and deaths. True if `out` holds another message from a node.
    bool        beat(const Message & msg);
    bool        next(Message & out, std::string & from, Millis timeout);
    void        admit(const std::shared_ptr<Peer> & peer, const Message & msg);
    std::string refusal(const Hello & hello) const;
    void        remove(const std::string & id, const std::string & how);
    void        check_lost() const;
    void        send(const std::string & id, const Message & msg);
    std::map<std::string, Ack> ask_all(MsgType type, const std::string & body, Millis timeout);

    Listener &                     listener_;
    const std::vector<std::string> chunk_hashes_;
    const ClusterConfig            cfg_;
    Membership                     members_;
    BoundedQueue<Event>            events_{256};
    std::map<std::string, Node>    nodes_;
    Plan                           plan_;
    std::string                    build_;    // of the first node; all others must match
    std::set<std::string>          in_plan_;  // every node that got the plan, also those without chunks
    std::map<std::string, std::string> lost_;     // nodes of the plan that died, and how
    std::map<uint64_t, std::string>    replays_;  // running replays, and the node that will acknowledge each
    // A node could not reach another. Usually that one has died, and its own
    // connection or heartbeat will say so within this time.
    std::string                           suspicion_;
    std::chrono::steady_clock::time_point suspicion_ends_;
    uint64_t                       epoch_    = 0;
    uint64_t                       batch_id_ = 0;

    mutable std::mutex                status_mu_;
    std::map<std::string, NodeStatus> status_;

    std::atomic<bool>        stop_{false};
    std::mutex               threads_mu_;
    std::vector<std::thread> readers_;
    std::thread              acceptor_;  // last: starts when the rest is ready
};

}  // namespace prism
