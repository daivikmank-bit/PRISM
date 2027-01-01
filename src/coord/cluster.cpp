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
            if (status == IoStatus::OK && (msg.type() != MsgType::HEARTBEAT || !members_.heartbeat(msg.text(), Clock::now()))) return;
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
    if (!in_plan_.empty()) return "the cluster is already running";
    if (nodes_.count(hello.node)) return "a node called " + hello.node + " has already joined";
    if (hello.chunks != chunk_hashes_) return "its chunk files differ from the coordinator's manifest";
    // Different builds round differently, which breaks token-exact results.
    if (!nodes_.empty() && hello.build != nodes_.begin()->second.hello.build) {
        return "its build differs from node " + nodes_.begin()->first + "\n  this node: " + hello.build
             + "\n  " + nodes_.begin()->first + ": " + nodes_.begin()->second.hello.build;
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
    log_line("node " + id + " joined from " + hello.address + ", " + std::to_string(hello.ram_bytes >> 20) + " MB RAM");
    if (peer->conn.send(make_control(MsgType::ACK, 0), cfg_.send_timeout) != IoStatus::OK) {
        members_.disconnected(id);
        remove(id, "cannot send to it");
    }
}

// Forgets a dead node. Throws if the current plan needs it.
void Cluster::remove(const std::string & id, const std::string & how) {
    const auto it = nodes_.find(id);
    if (it == nodes_.end()) return;
    it->second.peer->drop = true;
    nodes_.erase(it);
    log_line("lost node " + id + ": " + how);
    if (in_plan_.count(id)) throw NodeLost(id, how);
}

bool Cluster::next(Message & out, std::string & from, Millis timeout) {
    for (const auto & id : members_.sweep(Clock::now())) remove(id, "no heartbeat");

    Event e;
    if (!events_.pop(e, std::min(timeout, kPoll))) return false;
    const auto it = std::find_if(nodes_.begin(), nodes_.end(), [&](const auto & n) { return n.second.peer == e.peer; });
    if (it == nodes_.end()) {
        if (!e.closed && !e.peer->drop && e.msg.type() == MsgType::HELLO) admit(e.peer, e.msg);
        return false;  // anything else comes from a node that was refused or is dead
    }
    const std::string id = it->first;
    if (e.closed) {
        members_.disconnected(id);
        remove(id, e.why);
        return false;
    }
    if (e.msg.hdr.epoch != epoch_) {
        log_line("ignored a message from node " + id + " with epoch " + std::to_string(e.msg.hdr.epoch));
        return false;
    }
    if (e.msg.type() == MsgType::ERROR) throw std::runtime_error("node " + id + " failed: " + e.msg.text());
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
    for (const auto & [id, node] : nodes_) out.push_back({id, node.hello.address});
    return out;
}

void Cluster::send(const std::string & id, const Message & msg) {
    const IoStatus s = nodes_.at(id).peer->conn.send(msg, cfg_.send_timeout);
    if (s == IoStatus::OK) return;
    members_.disconnected(id);
    remove(id, s == IoStatus::TIMEOUT ? "it stopped reading" : "connection closed");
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

void Cluster::start(const Plan & plan) {
    if (plan.chunks.size() != chunk_hashes_.size()) throw std::invalid_argument("the plan does not cover every chunk");
    std::set<std::string> ids;
    for (const auto & c : plan.chunks) {
        if (!nodes_.count(c.node)) throw std::runtime_error("the plan uses node " + c.node + ", which is not connected");
        ids.insert(c.node);
    }
    // Workers outlive the coordinator, so start above every epoch they have seen.
    for (const auto & entry : nodes_) epoch_ = std::max(epoch_, entry.second.hello.epoch);
    ++epoch_;
    plan_    = plan;
    in_plan_ = ids;
    for (size_t i = 0; i < plan.chunks.size(); ++i) log_line("chunk " + std::to_string(i) + " -> node " + plan.chunks[i].node);

    const auto acks = ask_all(MsgType::PLAN, to_json(plan), cfg_.load_timeout);
    for (size_t i = 0; i < plan.chunks.size(); ++i) {
        const auto & have = acks.at(plan.chunks[i].node).chunks;
        if (std::none_of(have.begin(), have.end(), [&](const Ack::Chunk & c) { return c.chunk == i; })) {
            throw std::runtime_error("node " + plan.chunks[i].node + " did not load chunk " + std::to_string(i));
        }
    }
    log_line("epoch " + std::to_string(epoch_) + ": every chunk is loaded");
}

TopRows Cluster::step(const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens) {
    if (in_plan_.empty()) throw std::logic_error("step() before start()");
    send(plan_.chunks.front().node, make_tokens(0, epoch_, ++batch_id_, refs, tokens));

    const auto  deadline = Clock::now() + cfg_.step_timeout;
    Message     msg;
    std::string from;
    while (Clock::now() < deadline) {
        if (!next(msg, from, until(deadline))) continue;
        if (msg.type() == MsgType::LOGITS && msg.hdr.batch_id == batch_id_ && from == plan_.chunks.back().node) return msg.top();
        log_line("ignored an unexpected message from node " + from);
    }
    throw std::runtime_error("timed out waiting for logits");
}

void Cluster::end_seq(int32_t seq) {
    if (in_plan_.empty()) throw std::logic_error("end_seq() before start()");
    for (const auto & [id, ack] : ask_all(MsgType::SEQ_END, seq_end_json(seq), cfg_.step_timeout)) {
        for (const auto & c : ack.chunks) {
            if (seq < 0 || size_t(seq) >= c.last_pos.size() || c.last_pos[size_t(seq)] != -1) {
                throw std::runtime_error("node " + id + " did not clear sequence " + std::to_string(seq) + " in chunk " + std::to_string(c.chunk));
            }
        }
    }
}

void Cluster::idle() {
    Message     msg;
    std::string from;
    if (next(msg, from, Millis(0))) log_line("ignored an unexpected message from node " + from);
}

}  // namespace prism
