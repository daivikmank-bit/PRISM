// Decides which nodes are alive (plan section 5, "Detection").
#pragma once

#include <chrono>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace prism {

class Membership {
public:
    using Clock = std::chrono::steady_clock;

    explicit Membership(std::chrono::milliseconds interval = std::chrono::milliseconds(500), int max_missed = 4)
        : limit_(interval * max_missed) {}

    void join(const std::string & node, Clock::time_point now);
    // False if the node is unknown or already dead. A dead node that wakes up
    // must send HELLO again; a heartbeat alone never brings it back.
    bool heartbeat(const std::string & node, Clock::time_point now);
    // The socket closed, so there is no need to wait for missed beats.
    // Returns true if this call is what declared the node dead.
    bool disconnected(const std::string & node);
    // Nodes that died of silence since the last call; each death is reported once.
    std::vector<std::string> sweep(Clock::time_point now);
    std::vector<std::string> alive() const;

private:
    struct Node {
        Clock::time_point last_seen;
        bool              alive;
    };

    const Clock::duration       limit_;
    mutable std::mutex          mu_;  // heartbeats arrive on their own thread
    std::map<std::string, Node> nodes_;
};

}  // namespace prism
