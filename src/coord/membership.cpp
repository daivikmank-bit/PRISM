#include "coord/membership.h"

namespace prism {

void Membership::join(const std::string & node, Clock::time_point now) {
    std::lock_guard<std::mutex> lock(mu_);
    nodes_[node] = Node{now, true};
}

bool Membership::heartbeat(const std::string & node, Clock::time_point now) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = nodes_.find(node);
    if (it == nodes_.end() || !it->second.alive) return false;
    it->second.last_seen = now;
    return true;
}

bool Membership::disconnected(const std::string & node) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = nodes_.find(node);
    if (it == nodes_.end() || !it->second.alive) return false;
    it->second.alive = false;
    return true;
}

std::vector<std::string> Membership::sweep(Clock::time_point now) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string>    dead;
    for (auto & [name, node] : nodes_) {
        if (node.alive && now - node.last_seen >= limit_) {
            node.alive = false;
            dead.push_back(name);
        }
    }
    return dead;
}

std::vector<std::string> Membership::alive() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string>    out;
    for (const auto & [name, node] : nodes_) {
        if (node.alive) out.push_back(name);
    }
    return out;
}

}  // namespace prism
