#include "worker/worker.h"

#include "common/args.h"
#include "common/log.h"
#include "common/queue.h"

#include <atomic>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

namespace prism {

static const Millis kPoll(50);
static const Millis kConnect(5000);
static const Millis kRetry(1000);

// The coordinator has gone, or this node has to join again.
struct SessionOver : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Connections and threads that live as long as one coordinator connection.
struct Worker::Session {
    struct Event {
        Message     msg;
        std::string over;    // not empty: the session has ended, and why
        std::string broken;  // not empty: another node sent something unreadable
    };

    explicit Session(const WorkerConfig & c) : cfg(c), coord(connect_to(c.coord_host, c.coord_port, kConnect)) {}
    ~Session() {
        stop = true;
        inbox.close();
        for (auto & t : threads) t.join();
        for (auto & t : readers) t.join();  // safe: the accept thread has ended
    }

    void start(Listener & listener) {
        threads.emplace_back([this] { read_coordinator(); });
        threads.emplace_back([this] { send_heartbeats(); });
        threads.emplace_back([this, &listener] { accept_peers(listener); });
    }

    void read_coordinator() {
        while (!stop) {
            Event          e;
            const IoStatus s = coord.recv(e.msg, kPoll);
            if (s == IoStatus::TIMEOUT) continue;
            if (s != IoStatus::OK) e.over = s == IoStatus::CLOSED ? "the coordinator closed the connection" : "unreadable data: " + coord.error();
            const bool last = s != IoStatus::OK;
            if (!inbox.push(std::move(e)) || last) return;
        }
    }

    void send_heartbeats() {
        std::string why = "the coordinator stopped taking heartbeats";
        try {
            Connection conn(connect_to(cfg.coord_host, cfg.coord_port, kConnect));
            Message    unused;
            while (!stop) {
                if (conn.send(make_control(MsgType::HEARTBEAT, 0, cfg.node), cfg.send_timeout) != IoStatus::OK) break;
                // Nothing is ever sent back, so this waits one interval and notices a close.
                if (conn.recv(unused, cfg.heartbeat) != IoStatus::TIMEOUT) break;
            }
        } catch (const std::exception & e) {
            why = e.what();
        }
        if (!stop) inbox.push(Event{{}, why, ""});
    }

    void accept_peers(Listener & listener) {
        while (!stop) {
            try {
                Fd fd;
                if (listener.accept(fd, kPoll) != IoStatus::OK) continue;
                auto conn = std::make_shared<Connection>(std::move(fd));
                readers.emplace_back([this, conn] { read_peer(*conn); });
            } catch (const std::exception & e) {
                log_line(std::string("accept failed: ") + e.what());
                std::this_thread::sleep_for(kPoll);
            }
        }
    }

    void read_peer(Connection & conn) {
        while (!stop) {
            Event          e;
            const IoStatus s = conn.recv(e.msg, kPoll);
            if (s == IoStatus::TIMEOUT) continue;
            if (s == IoStatus::CLOSED) return;  // if that node died, the coordinator will notice
            if (s == IoStatus::BAD_MESSAGE) e.broken = conn.error();
            if (!inbox.push(std::move(e)) || s != IoStatus::OK) return;
        }
    }

    const WorkerConfig &     cfg;
    Connection               coord;  // read by its thread, written by the main thread
    BoundedQueue<Event>      inbox{64};
    std::atomic<bool>        stop{false};
    std::vector<std::thread> threads;
    std::vector<std::thread> readers;  // touched only by the accept thread until it ends
    std::map<std::string, std::unique_ptr<Connection>> peers;  // outgoing, by address
};

Worker::Worker(const WorkerConfig & cfg)
    : cfg_(cfg), manifest_(load_manifest(cfg.shard_dir)), listener_(cfg.listen_port, cfg.listen_host) {
    if (cfg.listen_host == "0.0.0.0") throw std::invalid_argument("--listen needs this machine's own address, which other nodes will use");
    for (const auto & c : manifest_.chunks) {
        std::error_code err;
        if (std::filesystem::file_size(c.path, err) != c.bytes || err) throw std::runtime_error(c.path + " is missing or incomplete");
    }
}

void Worker::run() {
    std::string last_problem;
    for (;;) {
        std::string problem;
        try {
            Session s(cfg_);
            last_problem.clear();
            serve(s);
        } catch (const Refused &) {
            throw;
        } catch (const std::exception & e) {
            problem = e.what();
        }
        stages_.clear();
        if (problem != last_problem) log_line(problem + "; trying to join again");
        last_problem = problem;
        std::this_thread::sleep_for(kRetry);
    }
}

void Worker::serve(Session & s) {
    Hello hello;
    hello.node      = cfg_.node;
    hello.address   = cfg_.listen_host + ":" + std::to_string(listener_.port());
    hello.build     = cfg_.build;
    hello.ram_bytes = uint64_t(sysconf(_SC_PHYS_PAGES)) * uint64_t(sysconf(_SC_PAGESIZE));
    hello.epoch     = gate_.current();
    hello.chunks    = manifest_.hashes();
    reply(s, make_control(MsgType::HELLO, 0, to_json(hello)));

    Message answer;
    if (s.coord.recv(answer, cfg_.send_timeout) != IoStatus::OK) throw SessionOver("the coordinator did not answer HELLO");
    if (answer.type() == MsgType::ERROR) throw Refused("the coordinator refused this node: " + answer.text());
    if (answer.type() != MsgType::ACK) throw SessionOver("unexpected answer to HELLO");
    log_line("joined as " + cfg_.node + ", reachable at " + hello.address);

    s.start(listener_);
    for (;;) {
        Session::Event e;
        if (!s.inbox.pop(e, kRetry)) continue;
        if (!e.over.empty()) throw SessionOver(e.over);
        try {
            if (!e.broken.empty()) throw std::runtime_error("unreadable data from another node: " + e.broken);
            handle(s, e.msg);
        } catch (const SessionOver &) {
            throw;
        } catch (const std::exception & err) {
            // Report it and carry on: the coordinator decides what happens next.
            log_line(std::string("error: ") + err.what());
            Message m      = make_control(MsgType::ERROR, gate_.current(), err.what());
            m.hdr.batch_id = e.msg.hdr.batch_id;
            reply(s, m);
        }
    }
}

void Worker::handle(Session & s, const Message & msg) {
    if (msg.type() == MsgType::PLAN) {
        s.peers.clear();
        load(msg);
        reply(s, ack(msg));
        return;
    }
    switch (gate_.check(msg.hdr.epoch)) {
        case EpochGate::Verdict::ACCEPT: break;
        case EpochGate::Verdict::STALE:
            log_line("dropped a message from old epoch " + std::to_string(msg.hdr.epoch));
            return;
        case EpochGate::Verdict::FUTURE:
            throw std::runtime_error("message from epoch " + std::to_string(msg.hdr.epoch) + ", but the plan here is " + std::to_string(gate_.current()));
    }
    switch (msg.type()) {
        case MsgType::TOKENS:
        case MsgType::ACT:
            forward(s, msg);
            return;
        case MsgType::SEQ_END: {
            const int32_t seq = parse_seq_end(msg.text());
            for (auto & entry : stages_) entry.second->clear(seq);
            reply(s, ack(msg));
            return;
        }
        default:
            throw std::runtime_error("message type " + std::to_string(msg.hdr.type) + " is not supported yet");
    }
}

void Worker::load(const Message & msg) {
    if (!gate_.advance(msg.hdr.epoch)) throw std::runtime_error("the plan is not newer than epoch " + std::to_string(gate_.current()));
    plan_ = Plan{};
    stages_.clear();
    Plan         plan  = parse_plan(msg.text());
    const size_t count = plan.chunks.size();
    if (count != manifest_.chunks.size()) throw std::runtime_error("the plan has a different number of chunks");

    StageConfig cfg;
    cfg.n_seq         = plan.n_seq;
    cfg.n_ctx_per_seq = plan.n_ctx_per_seq;
    cfg.n_batch       = plan.n_batch;
    cfg.n_threads     = cfg_.n_threads;
    for (size_t i = 0; i < count; ++i) {
        if (plan.chunks[i].node != cfg_.node) continue;
        const StageRole role = count == 1 ? StageRole::FULL : i == 0 ? StageRole::FIRST : i + 1 == count ? StageRole::LAST : StageRole::MIDDLE;
        stages_[static_cast<uint16_t>(i)] = std::make_unique<Stage>(manifest_.chunks[i].path, role, cfg);
        log_line("epoch " + std::to_string(msg.hdr.epoch) + ": loaded chunk " + std::to_string(i));
    }
    plan_ = std::move(plan);
}

// Runs the batch through every chunk this node has in a row, then sends it on.
void Worker::forward(Session & s, const Message & msg) {
    const Header h     = msg.hdr;
    const bool   first = h.dst_chunk == 0;
    if (first != (msg.type() == MsgType::TOKENS)) throw std::runtime_error("chunk 0 takes tokens and the others take activations");

    Batch in{msg.refs(), {}, {}};
    if (first) in.tokens = msg.tokens();
    else       in.embd   = msg.floats();

    for (uint16_t chunk = h.dst_chunk;; ++chunk) {
        const auto it = stages_.find(chunk);
        if (it == stages_.end()) throw std::runtime_error("chunk " + std::to_string(chunk) + " is not loaded here");
        Output out = it->second->decode(in);

        if (size_t(chunk) + 1 == plan_.chunks.size()) {
            reply(s, make_top(kCoordinator, h.epoch, h.batch_id, top_rows(out.refs, out.width, out.rows, plan_.top_k)));
            return;
        }
        const Assignment & next = plan_.chunks[size_t(chunk) + 1];
        if (next.node != cfg_.node) {
            auto & peer = s.peers[next.address];
            if (!peer) {
                const auto [host, port] = Args::parse_address(next.address);
                peer = std::make_unique<Connection>(connect_to(host, port, kConnect));
            }
            const Message act = make_rows(MsgType::ACT, static_cast<uint16_t>(chunk + 1), h.epoch, h.batch_id, out.refs, out.width, out.rows);
            if (peer->send(act, cfg_.send_timeout) != IoStatus::OK) {
                s.peers.erase(next.address);
                throw std::runtime_error("cannot send to node " + next.node + " at " + next.address);
            }
            return;
        }
        in = Batch{std::move(out.refs), {}, std::move(out.rows)};
    }
}

void Worker::reply(Session & s, const Message & msg) {
    if (s.coord.send(msg, cfg_.send_timeout) != IoStatus::OK) throw SessionOver("cannot send to the coordinator");
}

Message Worker::ack(const Message & request) const {
    Ack body;
    for (const auto & [chunk, stage] : stages_) {
        Ack::Chunk c{chunk, {}};
        for (uint32_t seq = 0; seq < plan_.n_seq; ++seq) c.last_pos.push_back(stage->last_pos(static_cast<int32_t>(seq)));
        body.chunks.push_back(std::move(c));
    }
    Message m      = make_control(MsgType::ACK, request.hdr.epoch, to_json(body));
    m.hdr.batch_id = request.hdr.batch_id;
    return m;
}

}  // namespace prism
