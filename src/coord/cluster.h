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

// A node that is part of the current plan died.
struct NodeLost : std::runtime_error {
    NodeLost(const std::string & id, const std::string & how) : std::runtime_error("lost node " + id + ": " + how), node(id) {}
    std::string node;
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
    // Sends the plan and waits until every node has loaded its chunks.
    void start(const Plan & plan);
    // Runs one batch through the whole pipeline.
    TopRows step(const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens);
    // Frees a sequence on every node. Its ID can be used again afterwards.
    void end_seq(int32_t seq);

    // Notices dead nodes while there is nothing to run. Call it regularly.
    void idle();

    uint64_t epoch() const { return epoch_; }

private:
    struct Peer {
        explicit Peer(Fd fd) : conn(std::move(fd)) {}
        Connection        conn;
        std::atomic<bool> drop{false};  // tells the reader thread to let go
    };
    struct Event {
        std::shared_ptr<Peer> peer;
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
    bool        next(Message & out, std::string & from, Millis timeout);
    void        admit(const std::shared_ptr<Peer> & peer, const Message & msg);
    std::string refusal(const Hello & hello) const;
    void        remove(const std::string & id, const std::string & how);
    void        send(const std::string & id, const Message & msg);
    // Sends `msg` to every node in the plan and returns their ACKs.
    std::map<std::string, Ack> ask_all(MsgType type, const std::string & body, Millis timeout);

    Listener &                     listener_;
    const std::vector<std::string> chunk_hashes_;
    const ClusterConfig            cfg_;
    Membership                     members_;
    BoundedQueue<Event>            events_{256};
    std::map<std::string, Node>    nodes_;
    Plan                           plan_;
    std::set<std::string>          in_plan_;  // empty until start()
    uint64_t                       epoch_    = 0;
    uint64_t                       batch_id_ = 0;

    std::atomic<bool>        stop_{false};
    std::mutex               threads_mu_;
    std::vector<std::thread> readers_;
    std::thread              acceptor_;  // last: starts when the rest is ready
};

}  // namespace prism
