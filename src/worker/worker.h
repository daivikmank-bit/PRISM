// One node: loads the chunks the plan gives it, runs batches through them and
// passes the result on (plan sections 2 and 7).
//
// The thread in run() does all the work and owns every stage. Other threads
// only read sockets into its inbox, and a separate thread and connection carry
// heartbeats, so a long decode never looks like a dead node.
#pragma once

#include "common/control.h"
#include "common/socket.h"
#include "worker/activation_log.h"
#include "worker/stage.h"

#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace prism {

struct WorkerConfig {
    std::string node;
    std::string coord_host;
    uint16_t    coord_port = 0;
    std::string listen_host;      // also the address other nodes are told to use
    uint16_t    listen_port = 0;  // 0 picks a free port
    std::string shard_dir;
    std::string build;            // see Hello::build
    int         n_threads = 4;
    uint64_t    memory_bytes = 0;  // most that chunks may use; 0 = 70% of the RAM
    Millis      heartbeat{500};
    Millis      send_timeout{10000};
};

// The coordinator will not take this node; trying again cannot help.
struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Worker {
public:
    // Throws if a chunk file is missing or has the wrong size.
    explicit Worker(const WorkerConfig & cfg);

    // Serves one coordinator after another; returns only by throwing Refused.
    void run();

private:
    struct Session;

    void    serve(Session & s);
    void    handle(Session & s, const Message & msg);
    void    load(const Message & msg);
    // Runs a batch through `chunk` and those after it on this node, and sends
    // the result on. `request` is the message this work belongs to.
    void    forward(Session & s, const Message & request, uint16_t chunk, Batch in);
    void    replay(Session & s, const Message & request);
    void    send_to(Session & s, const Assignment & node, const Message & msg);
    bool    is_remote(size_t chunk) const;  // true if the chunk after it is on another node
    void    reply(Session & s, const Message & msg);
    Message ack(const Message & request) const;

    WorkerConfig                               cfg_;
    Manifest                                   manifest_;
    Listener                                   listener_;
    EpochGate                                  gate_;    // survives a change of coordinator
    Plan                                       plan_;
    std::map<uint16_t, std::unique_ptr<Stage>> stages_;  // by chunk number
    std::map<uint16_t, ActivationLog>          logs_;    // what each chunk sent to another node
};

}  // namespace prism
