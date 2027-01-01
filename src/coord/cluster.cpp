#include "coord/cluster.h"

#include "common/log.h"

#include <algorithm>

namespace prism {

using Clock = std::chrono::steady_clock;

static const Millis kPoll(50);         // how quickly threads notice a stop or a missed heartbeat
static const Millis kFirstMsg(10000);  // a new connection must say what it is within this time

static Millis until(Clock::time_point deadline) {
    return std::max(Millis(0), std::chrono::duration_cast<Millis>(deadline - Clock::now()));
}

Cluster::Cluster(Listener & listener, std::vector<std::string> chunk_hashes, const ClusterConfig & cfg)
    : listener_(listener), chunk_hashes_(std::move(chunk_hashes)), cfg_(cfg), members_(cfg.heartbeat, cfg.max_missed),
      acceptor_([this] { accept_loop(); }) {}

Cluster::~Cluster() {
    stop_ = true;
    events_.close();
    acceptor_.join();
    for (auto & t : readers_) t.join();
}

void Cluster::accept_loop() {
    while (!stop_) {
        try {
            Fd fd;
            if (listener_.accept(fd, kPoll) != IoStatus::OK) continue;
            auto peer = std::make_shared<Peer>(std::move(fd));
            std::lock_guard<std::mutex> lock(threads_mu_);
            readers_.emplace_back([this, peer] { read_loop(peer); });
        } catch (const std::exception & e) {  // for example, out of file descriptors
            log_line(std::string("accept failed: ") + e.what());
            std::this_thread::sleep_for(kPoll);
        }
    }
}

// False if the message is no heartbeat of a live node.
bool Cluster::beat(const Message & msg) {
    if (msg.type() != MsgType::HEARTBEAT) return false;
    Heartbeat h;
    try {
        h = parse_heartbeat(msg.text());
    } catch (const std::runtime_error & e) {
        log_line(e.what());
        return false;
    }
    if (!members_.heartbeat(h.node, Clock::now())) return false;
    std::lock_guard<std::mutex> lock(status_mu_);
    status_[h.node].last = h;
    return true;
}

void Cluster::read_loop(std::shared_ptr<Peer> peer) {
    Message    msg;
    IoStatus   status   = IoStatus::TIMEOUT;
    const auto deadline = Clock::now() + kFirstMsg;
    while (!stop_ && status == IoStatus::TIMEOUT && Clock::now() < deadline) status = peer->conn.recv(msg, kPoll);
    if (status != IoStatus::OK) return;

    if (msg.type() == MsgType::HEARTBEAT) {
        // A refused heartbeat closes the connection. That is how a node that was
        // frozen for too long learns that it has to join again.
        while (!stop_) {
            if (status == IoStatus::OK && !beat(msg)) return;
            if (status != IoStatus::OK && status != IoStatus::TIMEOUT) return;
            status = peer->conn.recv(msg, kPoll);
        }
        return;
    }
    if (msg.type() != MsgType::HELLO) return;
    while (!stop_ && !peer->drop) {
        if (status == IoStatus::OK) {
            if (!events_.push(Event{peer, false, "", std::move(msg)})) return;
        } else if (status != IoStatus::TIMEOUT) {
            const std::string why = status == IoStatus::CLOSED ? "connection closed" : "sent a malformed message: " + peer->conn.error();
            events_.push(Event{peer, true, why, {}});
            return;
        }
        status = peer->conn.recv(msg, kPoll);
    }
}

std::string Cluster::refusal(const Hello & hello) const {
    if (nodes_.count(hello.node)) return "a node called " + hello.node + " has already joined";
    if (hello.chunks != chunk_hashes_) return "its chunk files differ from the coordinator's manifest";
    // Different builds round differently, which breaks token-exact results.
    if (!build_.empty() && hello.build != build_) {
        return "its build differs from the other nodes\n  this node: " + hello.build + "\n  the others: " + build_;
    }
    return "";
}

void Cluster::admit(const std::shared_ptr<Peer> & peer, const Message & msg) {
    std::string reason, id = "?";
    Hello       hello;
    try {
        hello  = parse_hello(msg.text());
        id     = hello.node;
        reason = refusal(hello);
    } catch (const std::runtime_error & e) {
        reason = e.what();
    }
    if (!reason.empty()) {
        log_line("refused node " + id + ": " + reason);
        peer->conn.send(make_control(MsgType::ERROR, 0, reason), cfg_.send_timeout);
        peer->drop = true;
        return;
    }
    members_.join(id, Clock::now());
    nodes_[id] = Node{peer, hello};
    if (build_.empty()) build_ = hello.build;
    {
        std::lock_guard<std::mutex> lock(status_mu_);
        status_[id] = {{id, hello.address, hello.memory_bytes}, true, {}};
    }
    log_line("node " + id + " joined from " + hello.address + ", " + std::to_string(hello.memory_bytes >> 20) + " of "
             + std::to_string(hello.ram_bytes >> 20) + " MB RAM for chunks");
    if (peer->conn.send(make_control(MsgType::ACK, 0), cfg_.send_timeout) != IoStatus::OK) {
        members_.disconnected(id);
        remove(id, "cannot send to it");
    }
}

// Forgets a dead node. check_lost() then reports it if it had the current plan.
void Cluster::remove(const std::string & id, const std::string & how) {
    const auto it = nodes_.find(id);
    if (it == nodes_.end()) return;
    it->second.peer->drop = true;
    nodes_.erase(it);
    {
        std::lock_guard<std::mutex> lock(status_mu_);
        status_[id].alive = false;
    }
    log_line("lost node " + id + ": " + how);
    if (in_plan_.count(id)) lost_[id] = how;
}

void Cluster::check_lost() const {
    if (lost_.empty()) return;
    std::string what;
    for (const auto & [id, how] : lost_) what += (what.empty() ? "lost node " : ", lost node ") + id + ": " + how;
    throw NodeLost(what);
}

std::set<std::string> Cluster::take_lost() {
    std::set<std::string> out;
    for (const auto & entry : lost_) out.insert(entry.first);
    lost_.clear();
    return out;
}

std::vector<NodeInfo> Cluster::nodes() const {
    std::vector<NodeInfo> out;
    for (const auto & [id, node] : nodes_) out.push_back({id, node.hello.address, node.hello.memory_bytes});
    return out;
}

std::vector<NodeStatus> Cluster::status() const {
    std::lock_guard<std::mutex> lock(status_mu_);
    std::vector<NodeStatus>     out;
    for (const auto & entry : status_) out.push_back(entry.second);
    return out;
}

bool Cluster::next(Message & out, std::string & from, Millis timeout) {
    for (const auto & id : members_.sweep(Clock::now())) remove(id, "no heartbeat");
    check_lost();
    if (!suspicion_.empty() && Clock::now() >= suspicion_ends_) throw std::runtime_error(suspicion_);

    Event e;
    if (!events_.pop(e, std::min(timeout, kPoll)) || !e.peer) return false;
    const auto it = std::find_if(nodes_.begin(), nodes_.end(), [&](const auto & n) { return n.second.peer == e.peer; });
    if (it == nodes_.end()) {
        if (!e.closed && !e.peer->drop && e.msg.type() == MsgType::HELLO) admit(e.peer, e.msg);
        return false;  // anything else comes from a node that was refused or is dead
    }
    const std::string id = it->first;
    if (e.closed) {
        members_.disconnected(id);
        remove(id, e.why);
        check_lost();
        return false;
    }
    if (e.msg.hdr.epoch != epoch_) {
        log_line("ignored a message from node " + id + " with epoch " + std::to_string(e.msg.hdr.epoch));
        return false;
    }
    if (e.msg.type() == MsgType::ERROR) {
        const std::string what = "node " + id + " failed: " + e.msg.text();
        if (!(e.msg.hdr.flags & kFlagPeer)) throw std::runtime_error(what);
        log_line(what);
        suspicion_      = what;
        suspicion_ends_ = Clock::now() + cfg_.heartbeat * (cfg_.max_missed + 1);
        return false;
    }
    out  = std::move(e.msg);
    from = id;
    return true;
}

std::vector<Assignment> Cluster::wait_for_nodes(size_t count, Millis timeout) {
    const auto  deadline = Clock::now() + timeout;
    Message     msg;
    std::string from;
    while (nodes_.size() < count) {
        if (Clock::now() >= deadline) {
            throw std::runtime_error("only " + std::to_string(nodes_.size()) + " of " + std::to_string(count) + " nodes joined in time");
        }
        next(msg, from, until(deadline));
    }
    std::vector<Assignment> out;
    for (const auto & [id, node] : nodes_) out.push_back({id, node.hello.address, true});
    return out;
}

void Cluster::send(const std::string & id, const Message & msg) {
    check_lost();
    const IoStatus s = nodes_.at(id).peer->conn.send(msg, cfg_.send_timeout);
    if (s == IoStatus::OK) return;
    members_.disconnected(id);
    remove(id, s == IoStatus::TIMEOUT ? "it stopped reading" : "connection closed");
    check_lost();
}

std::map<std::string, Ack> Cluster::ask_all(MsgType type, const std::string & body, Millis timeout) {
    Message request      = make_control(type, epoch_, body);
    request.hdr.batch_id = ++batch_id_;  // echoed in the ACK
    for (const auto & id : in_plan_) send(id, request);

    const auto                 deadline = Clock::now() + timeout;
    std::map<std::string, Ack> acks;
    Message                    msg;
    std::string                from;
    while (acks.size() < in_plan_.size()) {
        if (Clock::now() >= deadline) throw std::runtime_error("timed out waiting for acknowledgements");
        if (!next(msg, from, until(deadline))) continue;
        if (msg.type() != MsgType::ACK || msg.hdr.batch_id != batch_id_) {
            log_line("ignored an unexpected message from node " + from);
            continue;
        }
        acks[from] = parse_ack(msg.text());
    }
    return acks;
}

std::map<std::string, Ack> Cluster::ask_all(MsgType type, const std::string & body) {
    if (in_plan_.empty()) throw std::logic_error("there is no plan yet");
    return ask_all(type, body, cfg_.step_timeout);
}

std::map<std::string, Ack> Cluster::change_plan(const Plan & plan) {
    if (plan.chunks.size() != chunk_hashes_.size()) throw std::invalid_argument("the plan does not cover every chunk");
    check_lost();
    for (const auto & c : plan.chunks) {
        if (!nodes_.count(c.node)) throw std::runtime_error("the plan uses node " + c.node + ", which is not connected");
    }
    in_plan_.clear();
    replays_.clear();
    // Workers outlive the coordinator, so start above every epoch they have seen.
    for (const auto & [id, node] : nodes_) {
        epoch_ = std::max(epoch_, node.hello.epoch);
        in_plan_.insert(id);
    }
    ++epoch_;
    plan_ = plan;
    suspicion_.clear();

    auto acks = ask_all(MsgType::PLAN, to_json(plan), cfg_.load_timeout);
    for (size_t i = 0; i < plan.chunks.size(); ++i) {
        const auto & have = acks.at(plan.chunks[i].node).chunks;
        if (std::none_of(have.begin(), have.end(), [&](const Ack::Chunk & c) { return c.chunk == i; })) {
            throw std::runtime_error("node " + plan.chunks[i].node + " did not load chunk " + std::to_string(i));
        }
    }
    return acks;
}

void Cluster::wake() { events_.push(Event{}); }

TopRows Cluster::step(const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens, const std::atomic<bool> * stop) {
    if (in_plan_.empty()) throw std::logic_error("there is no plan yet");
    send(plan_.chunks.front().node, make_tokens(0, epoch_, ++batch_id_, refs, tokens));

    const auto  deadline = Clock::now() + cfg_.step_timeout;
    Message     msg;
    std::string from;
    while (Clock::now() < deadline) {
        if (stop && *stop) throw Interrupted();
        if (!next(msg, from, until(deadline))) continue;
        if (msg.type() == MsgType::LOGITS && msg.hdr.batch_id == batch_id_ && from == plan_.chunks.back().node) return msg.top();
        log_line("ignored an unexpected message from node " + from);
    }
    throw std::runtime_error("timed out waiting for logits");
}

uint64_t Cluster::begin_replay(uint16_t chunk, const std::vector<ReplayRequest::Rows> & rows, const std::vector<std::vector<int32_t>> & tokens) {
    Message msg;
    if (chunk == 0) {
        std::vector<TokenRef> refs;
        std::vector<int32_t>  values;
        for (const auto & r : rows) {
            for (int32_t pos = r.first; pos < r.first + r.count; ++pos) {
                refs.push_back({r.seq, pos});
                values.push_back(tokens.at(size_t(r.seq)).at(size_t(pos)));
            }
        }
        msg           = make_tokens(0, epoch_, 0, refs, values);
        msg.hdr.flags = kFlagReplay;
    } else {
        msg = make_control(MsgType::REPLAY, epoch_, to_json(ReplayRequest{uint16_t(chunk - 1), rows}));
    }
    msg.hdr.batch_id = ++batch_id_;
    send(plan_.chunks.at(chunk == 0 ? 0 : chunk - 1u).node, msg);
    replays_[batch_id_] = plan_.chunks.at(chunk).node;
    return batch_id_;
}

uint64_t Cluster::finish_replay() {
    Message     msg;
    const auto  deadline = Clock::now() + cfg_.step_timeout;
    std::string from;
    while (Clock::now() < deadline) {
        if (!next(msg, from, until(deadline))) continue;
        const auto it = replays_.find(msg.hdr.batch_id);
        if (msg.type() == MsgType::ACK && it != replays_.end() && it->second == from) {
            replays_.erase(it);
            return msg.hdr.batch_id;
        }
        log_line("ignored an unexpected message from node " + from);
    }
    throw std::runtime_error("timed out waiting for a replay");
}

void Cluster::end_seq(int32_t seq) {
    for (const auto & [id, ack] : ask_all(MsgType::SEQ_END, seq_end_json(seq))) {
        for (const auto & c : ack.chunks) {
            if (seq < 0 || size_t(seq) >= c.last_pos.size() || c.last_pos[size_t(seq)] != -1) {
                throw std::runtime_error("node " + id + " did not clear sequence " + std::to_string(seq) + " in chunk " + std::to_string(c.chunk));
            }
        }
    }
}

void Cluster::idle(Millis wait) {
    Message     msg;
    std::string from;
    if (next(msg, from, wait)) log_line("ignored an unexpected message from node " + from);
}

}  // namespace prism
