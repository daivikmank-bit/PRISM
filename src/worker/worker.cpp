#include "worker/worker.h"

#include "common/args.h"
#include "common/log.h"
#include "common/queue.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef __APPLE__
#include <mach/mach.h>
#else
#include <fstream>
#endif

namespace prism {

static const Millis kPoll(50);
static const Millis kConnect(5000);
static const Millis kRetry(1000);

// Memory this process uses now, including the parts of the model files in RAM.
static uint64_t rss_bytes() {
#ifdef __APPLE__
    mach_task_basic_info   info;
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    return task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &n) == KERN_SUCCESS ? info.resident_size : 0;
#else
    uint64_t      total = 0, resident = 0;
    std::ifstream in("/proc/self/statm");
    return in >> total >> resident ? resident * uint64_t(sysconf(_SC_PAGESIZE)) : 0;
#endif
}

// The coordinator has gone, or this node has to join again.
struct SessionOver : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The fault is most likely the other node's.
struct PeerUnreachable : std::runtime_error {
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
            if (s == IoStatus::OK && e.msg.type() == MsgType::PLAN) newest_epoch = e.msg.hdr.epoch;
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
                if (conn.send(make_control(MsgType::HEARTBEAT, 0, to_json(Heartbeat{cfg.node, rss_bytes(), uint32_t(inbox.size())})), cfg.send_timeout) != IoStatus::OK) break;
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
    std::atomic<uint64_t>    newest_epoch{0};  // of a PLAN that may still be waiting in the inbox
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
        logs_.clear();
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
    hello.memory_bytes = cfg_.memory_bytes ? cfg_.memory_bytes : hello.ram_bytes / 10 * 7;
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
            if (dynamic_cast<const PeerUnreachable *>(&err)) m.hdr.flags = kFlagPeer;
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
    // A newer plan is already in the inbox: do not spend time on a lost batch.
    if (msg.hdr.epoch < s.newest_epoch) return;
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
            if (msg.hdr.dst_chunk != 0) throw std::runtime_error("only chunk 0 takes tokens");
            forward(s, msg, 0, Batch{msg.refs(), msg.tokens(), {}});
            return;
        case MsgType::ACT:
            if (msg.hdr.dst_chunk == 0) throw std::runtime_error("chunk 0 does not take activations");
            forward(s, msg, msg.hdr.dst_chunk, Batch{msg.refs(), {}, msg.floats()});
            return;
        case MsgType::REPLAY:
            replay(s, msg);
            return;
        case MsgType::TRIM: {
            const std::vector<int32_t> last_pos = parse_trim(msg.text());
            for (size_t seq = 0; seq < last_pos.size(); ++seq) {
                for (auto & entry : stages_) entry.second->trim(int32_t(seq), last_pos[seq]);
                for (auto & entry : logs_) entry.second.trim(int32_t(seq), last_pos[seq]);
            }
            reply(s, ack(msg));
            return;
        }
        case MsgType::RESUME:
            // A log is needed until every chunk is rebuilt, even if its hop is now local.
            for (auto it = logs_.begin(); it != logs_.end();) it = is_remote(it->first) ? std::next(it) : logs_.erase(it);
            reply(s, ack(msg));
            return;
        case MsgType::SEQ_END: {
            const int32_t seq = parse_seq_end(msg.text());
            for (auto & entry : stages_) entry.second->clear(seq);
            for (auto & entry : logs_) entry.second.clear(seq);
            reply(s, ack(msg));
            return;
        }
        default:
            throw std::runtime_error("message type " + std::to_string(msg.hdr.type) + " is not supported yet");
    }
}

bool Worker::is_remote(size_t chunk) const { return chunk + 1 < plan_.chunks.size() && plan_.chunks[chunk + 1].node != cfg_.node; }

void Worker::load(const Message & msg) {
    if (!gate_.advance(msg.hdr.epoch)) throw std::runtime_error("the plan is not newer than epoch " + std::to_string(gate_.current()));
    Plan         plan  = parse_plan(msg.text());
    const size_t count = plan.chunks.size();
    if (count != manifest_.chunks.size()) throw std::runtime_error("the plan has a different number of chunks");
    plan_ = std::move(plan);

    // Free memory first: the chunks that leave may be what makes room for the new ones.
    for (auto it = stages_.begin(); it != stages_.end();) {
        if (plan_.chunks[it->first].node == cfg_.node) { ++it; continue; }
        logs_.erase(it->first);
        it = stages_.erase(it);
    }
    StageConfig cfg;
    cfg.n_seq         = plan_.n_seq;
    cfg.n_ctx_per_seq = plan_.n_ctx_per_seq;
    cfg.n_batch       = plan_.n_batch;
    cfg.n_threads     = cfg_.n_threads;
    for (size_t i = 0; i < count; ++i) {
        const auto chunk = static_cast<uint16_t>(i);
        if (plan_.chunks[i].node != cfg_.node) continue;
        if (!plan_.chunks[i].rebuild) {
            if (!stages_.count(chunk)) throw std::runtime_error("chunk " + std::to_string(i) + " should already be here, but is not");
            continue;
        }
        const StageRole role = count == 1 ? StageRole::FULL : i == 0 ? StageRole::FIRST : i + 1 == count ? StageRole::LAST : StageRole::MIDDLE;
        logs_.erase(chunk);
        stages_.erase(chunk);
        auto & stage = stages_[chunk] = std::make_unique<Stage>(manifest_.chunks[i].path, role, cfg);
        if (is_remote(i)) logs_.emplace(chunk, ActivationLog(stage->n_embd()));
        log_line("epoch " + std::to_string(msg.hdr.epoch) + ": loaded chunk " + std::to_string(i));
    }
}

void Worker::forward(Session & s, const Message & request, uint16_t chunk, Batch in) {
    const Header h      = request.hdr;
    const bool   replay = h.flags & kFlagReplay;
    for (;; ++chunk) {
        const auto it = stages_.find(chunk);
        if (it == stages_.end()) throw std::runtime_error("chunk " + std::to_string(chunk) + " is not loaded here");
        Output out = it->second->decode(in);

        const bool last = size_t(chunk) + 1 == plan_.chunks.size();
        if (is_remote(chunk)) logs_.at(chunk).append(out.refs, out.rows);
        // The next chunk has seen a replay before, unless it is being rebuilt here too.
        if (replay && (last || is_remote(chunk) || !plan_.chunks[size_t(chunk) + 1].rebuild)) return reply(s, ack(request));
        if (last) return reply(s, make_top(kCoordinator, h.epoch, h.batch_id, top_rows(out.refs, out.width, out.rows, plan_.top_k)));
        if (is_remote(chunk)) {
            return send_to(s, plan_.chunks[size_t(chunk) + 1],
                           make_rows(MsgType::ACT, static_cast<uint16_t>(chunk + 1), h.epoch, h.batch_id, out.refs, out.width, out.rows));
        }
        in = Batch{std::move(out.refs), {}, std::move(out.rows)};
    }
}

// Sends part of a log to the chunk after it, which may be on this node by now.
void Worker::replay(Session & s, const Message & request) {
    const ReplayRequest r   = parse_replay(request.text());
    const auto          log = logs_.find(r.chunk);
    if (log == logs_.end()) throw std::runtime_error("there is no activation log for chunk " + std::to_string(r.chunk));
    Batch batch;
    for (const auto & range : r.rows) {
        const auto rows = log->second.read(range.seq, range.first, range.count);
        for (int32_t i = 0; i < range.count; ++i) batch.refs.push_back({range.seq, range.first + i});
        batch.embd.insert(batch.embd.end(), rows.begin(), rows.end());
    }
    const auto next   = static_cast<uint16_t>(r.chunk + 1);
    Message    msg    = make_rows(MsgType::ACT, next, request.hdr.epoch, request.hdr.batch_id, batch.refs,
                                  static_cast<uint32_t>(batch.embd.size() / std::max<size_t>(1, batch.refs.size())), batch.embd);
    msg.hdr.flags = kFlagReplay;
    if (is_remote(r.chunk)) send_to(s, plan_.chunks[next], msg);
    else                    forward(s, msg, next, std::move(batch));
}

void Worker::send_to(Session & s, const Assignment & node, const Message & msg) {
    const std::string what = "cannot send to node " + node.node + " at " + node.address;
    auto &            peer = s.peers[node.address];
    // A machine without power never answers. Once the coordinator has a new plan
    // there is no point in waiting for it, and every survivor is needed.
    const GiveUp outdated = [&] { return s.newest_epoch > msg.hdr.epoch; };
    if (!peer) {
        const auto [host, port] = Args::parse_address(node.address);
        try {
            peer = std::make_unique<Connection>(connect_to(host, port, kConnect, outdated));
        } catch (const std::runtime_error & e) {
            throw PeerUnreachable(what + ": " + e.what());
        }
    }
    if (peer->send(msg, cfg_.send_timeout, outdated) != IoStatus::OK) {
        s.peers.erase(node.address);
        throw PeerUnreachable(what);
    }
}

void Worker::reply(Session & s, const Message & msg) {
    if (s.coord.send(msg, cfg_.send_timeout) != IoStatus::OK) throw SessionOver("cannot send to the coordinator");
}

Message Worker::ack(const Message & request) const {
    Ack body;
    for (const auto & [chunk, stage] : stages_) {
        Ack::Chunk c{chunk, {}, {}};
        const auto log = logs_.find(chunk);
        for (int32_t seq = 0; seq < static_cast<int32_t>(plan_.n_seq); ++seq) {
            c.last_pos.push_back(stage->last_pos(seq));
            if (log != logs_.end()) c.log_pos.push_back(log->second.last_pos(seq));
        }
        body.chunks.push_back(std::move(c));
    }
    Message m      = make_control(MsgType::ACK, request.hdr.epoch, to_json(body));
    m.hdr.batch_id = request.hdr.batch_id;
    return m;
}

}  // namespace prism
