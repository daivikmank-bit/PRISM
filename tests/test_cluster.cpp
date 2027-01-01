// The coordinator against fake workers: who may join, how a lost node is
// reported, and which messages are ignored. No model is involved.
#include "check.h"
#include "common/control.h"
#include "common/queue.h"
#include "coord/cluster.h"
#include "coord/planner.h"

#include <cctype>
#include <functional>
#include <thread>

using namespace prism;

static const Millis                   kWait(10000);
static const std::vector<std::string> kHashes = {"hash0", "hash1", "hash2"};

static ClusterConfig config() {
    ClusterConfig c;
    c.heartbeat    = Millis(50);
    c.max_missed   = 10;
    c.send_timeout = c.load_timeout = c.step_timeout = kWait;
    return c;
}

static Hello hello(const std::string & node, const std::string & build = "build", uint64_t epoch = 0) {
    return Hello{node, "127.0.0.1:1", build, 1, epoch, kHashes};
}

struct FakeWorker {
    Connection conn;
    Hello      me;

    FakeWorker(uint16_t port, Hello h) : conn(connect_to("127.0.0.1", port, kWait)), me(std::move(h)) {
        CHECK(conn.send(make_control(MsgType::HELLO, 0, to_json(me)), kWait) == IoStatus::OK);
    }
    Message recv() {
        Message m;
        CHECK(conn.recv(m, kWait) == IoStatus::OK);
        return m;
    }
    void send(const Message & m) { CHECK(conn.send(m, kWait) == IoStatus::OK); }
    void ack(const Message & request, const Ack & body) {
        Message m      = make_control(MsgType::ACK, request.hdr.epoch, to_json(body));
        m.hdr.batch_id = request.hdr.batch_id;
        send(m);
    }
};

static std::thread heartbeats(uint16_t port, const std::string & node, std::atomic<bool> & stop) {
    return std::thread([port, node, &stop] {
        Connection conn(connect_to("127.0.0.1", port, kWait));
        while (!stop && conn.send(make_control(MsgType::HEARTBEAT, 0, node), kWait) == IoStatus::OK) std::this_thread::sleep_for(Millis(50));
    });
}

static std::string error_of(const std::function<void()> & f) {
    try { f(); } catch (const std::exception & e) { return e.what(); }
    return "";
}
static bool has(const std::string & text, const std::string & part) { return text.find(part) != std::string::npos; }

static void json_bodies() {
    const Hello h = parse_hello(to_json(hello("a", "x \"quoted\" | y", 7)));
    CHECK(h.node == "a" && h.build == "x \"quoted\" | y" && h.epoch == 7 && h.chunks == kHashes);
    Plan p;
    p.chunks = {{"a", "h:1", true}, {"b", "h:2", false}};
    const Plan q = parse_plan(to_json(p));
    CHECK(q.n_seq == p.n_seq && q.top_k == p.top_k && q.chunks.size() == 2 && q.chunks[1].node == "b" && q.chunks[1].address == "h:2");
    CHECK(parse_ack(to_json(Ack{{{2, {-1, 5}, {}}}})).chunks[0].last_pos == (std::vector<int32_t>{-1, 5}));
    CHECK(parse_seq_end(seq_end_json(3)) == 3);

    CHECK(parse_trim(trim_json({4, -1})) == (std::vector<int32_t>{4, -1}));
    const ReplayRequest r = parse_replay(to_json(ReplayRequest{5, {{1, 0, 128}, {2, 7, 1}}}));
    CHECK(r.chunk == 5 && r.rows.size() == 2 && r.rows[1].seq == 2 && r.rows[1].first == 7 && r.rows[1].count == 1);

    for (const char * bad : {"", "{", "[]", "{}", "null", "{\"node\":1}"}) {
        CHECK(throws([&] { parse_hello(bad); }) && throws([&] { parse_plan(bad); }));
        CHECK(throws([&] { parse_ack(bad); }) && throws([&] { parse_seq_end(bad); }));
        CHECK(throws([&] { parse_trim(bad); }) && throws([&] { parse_replay(bad); }));
    }
    for (const char * n_seq : {"0", "-1", "1.5", "257", "4294967297", "\"8\""}) {
        const std::string text = std::string("{\"n_seq\":") + n_seq
            + ",\"n_ctx_per_seq\":8,\"n_batch\":8,\"top_k\":8,\"chunks\":[{\"node\":\"a\",\"address\":\"h:1\",\"rebuild\":true}]}";
        CHECK(has(error_of([&] { parse_plan(text); }), "n_seq"));
    }
}

// `now` and `owners`: one letter per chunk, in lower case if its state is lost.
static std::string rebuilt(const std::string & now, const std::string & owners) {
    std::vector<ChunkState>  state;
    std::vector<std::string> to;
    for (size_t i = 0; i < now.size(); ++i) {
        const auto node = [](char c) { return std::string(1, char(std::toupper(c))); };
        const bool valid = std::isupper(now[i]) != 0;
        state.push_back({node(now[i]), valid, valid && i + 1 < now.size() && node(now[i + 1]) != node(now[i])});
        to.push_back(std::string(1, owners[i]));
    }
    std::string out;
    for (const bool b : chunks_to_rebuild(state, to)) out += b ? '#' : '.';
    return out;
}

static void what_to_rebuild() {
    CHECK(rebuilt("AABBCCDD", "AABBCCDD") == "........");
    CHECK(rebuilt("AABBCCDD", "AABBBDDD") == "....##..");  // node C died: only its chunks
    CHECK(rebuilt("AABBCCDD", "AABCCCDD") == "..##....");  // chunk 3 leaves B, and nothing logged its input
    CHECK(rebuilt("AABBCCDD", "AACBCCDD") == "..#.....");  // chunk 2 leaves B: node A has the log
    CHECK(rebuilt("AAAABBBB", "AAABBBBB") == "####....");  // no log anywhere in A: back to the tokens
    CHECK(rebuilt("AABbCCDD", "AABBCCDD") == "..##....");  // lost in place
    CHECK(rebuilt("aaaa", "AABB") == "####");              // the first plan
    CHECK(throws([] { chunks_to_rebuild({{"A", true, true}}, {}); }));
}

static void planner() {
    const std::vector<Assignment> nodes = {{"a", "1", true}, {"b", "2", true}, {"c", "3", true}};
    std::string                   got;
    for (const auto & c : spread_evenly(8, nodes)) got += c.node;
    CHECK(got == "aaabbbcc");
    CHECK(throws([&] { spread_evenly(2, nodes); }) && throws([] { spread_evenly(2, {}); }));
}

static void queue_blocks_and_closes() {
    BoundedQueue<int> q(2);
    int               v = 0;
    CHECK(!q.pop(v, Millis(1)));
    CHECK(q.push(1) && q.push(2));
    std::thread producer([&] { CHECK(q.push(3)); CHECK(!q.push(4)); });  // both wait for room
    CHECK(q.pop(v, kWait) && v == 1);
    std::this_thread::sleep_for(Millis(20));
    q.close();
    producer.join();
    CHECK(q.pop(v, kWait) && v == 2 && q.pop(v, kWait) && v == 3 && !q.pop(v, kWait));
}

static void unsuitable_nodes_are_refused() {
    Listener listener(0);
    Cluster  cluster(listener, kHashes, config());
    std::atomic<bool> stop{false};
    std::thread workers([&] {
        FakeWorker a(listener.port(), hello("a"));
        CHECK(a.recv().type() == MsgType::ACK);
        std::thread beat = heartbeats(listener.port(), "a", stop);

        Hello other_files  = hello("b");
        other_files.chunks = {"hash0", "hash1", "other"};
        const std::vector<std::pair<Hello, std::string>> cases = {
            {hello("a"), "already joined"}, {hello("b", "other build"), "build differs"}, {other_files, "chunk files differ"}, {hello(""), "empty node id"}};
        for (const auto & [h, reason] : cases) {
            FakeWorker    w(listener.port(), h);
            const Message m = w.recv();
            CHECK(m.type() == MsgType::ERROR && has(m.text(), reason));
        }
        FakeWorker b(listener.port(), hello("b"));
        CHECK(b.recv().type() == MsgType::ACK);
        while (!stop) std::this_thread::sleep_for(Millis(5));
        beat.join();
    });
    const auto nodes = cluster.wait_for_nodes(2, kWait);
    CHECK(nodes.size() == 2 && nodes[0].node == "a" && nodes[1].node == "b");
    stop = true;
    workers.join();
}

enum class Fault { NONE, CLOSES, GOES_SILENT, NEIGHBOUR_KNOWS_FIRST, ONLY_UNREACHABLE, REPORTS_ERROR, KEEPS_SEQUENCE, SKIPS_CHUNK };

// Two nodes, one step, one SEQ_END. Returns the coordinator's error, if any.
static std::string run_with(Fault fault, uint64_t & epoch) {
    Listener          listener(0);
    std::atomic<bool> stop{false}, silent{false};
    std::string       error;
    const TopRows     answer{{{0, 1}}, 2, {{9, 1.5f}, {4, 0.5f}}};

    std::thread worker([&] {
        FakeWorker a(listener.port(), hello("a", "build", 41)), b(listener.port(), hello("b"));
        CHECK(a.recv().type() == MsgType::ACK && b.recv().type() == MsgType::ACK);
        std::thread beat_a = heartbeats(listener.port(), "a", stop), beat_b = heartbeats(listener.port(), "b", silent);
        auto        finish = [&] {
            while (!stop) std::this_thread::sleep_for(Millis(5));
            silent = true;
            beat_a.join();
            beat_b.join();
        };
        const Message pa = a.recv(), pb = b.recv();
        CHECK(pa.type() == MsgType::PLAN && parse_plan(pa.text()).chunks.size() == 3);
        a.ack(pa, Ack{{{0, {-1}, {}}, {1, {-1}, {}}}});
        b.ack(pb, fault == Fault::SKIPS_CHUNK ? Ack{} : Ack{{{2, {-1}, {}}}});
        if (fault == Fault::SKIPS_CHUNK) return finish();

        const Message t = a.recv();
        CHECK(t.type() == MsgType::TOKENS && t.hdr.dst_chunk == 0 && t.tokens() == (std::vector<int32_t>{5, 6}));
        Message unreachable   = make_control(MsgType::ERROR, t.hdr.epoch, "cannot send to node b");
        unreachable.hdr.flags = kFlagPeer;
        switch (fault) {
            case Fault::NEIGHBOUR_KNOWS_FIRST:
                a.send(unreachable);
                std::this_thread::sleep_for(Millis(100));
                b.conn = Connection(connect_to("127.0.0.1", listener.port(), kWait));
                return finish();
            case Fault::ONLY_UNREACHABLE: a.send(unreachable); return finish();
            case Fault::CLOSES:        b.conn = Connection(connect_to("127.0.0.1", listener.port(), kWait)); return finish();
            case Fault::GOES_SILENT:   silent = true; return finish();
            case Fault::REPORTS_ERROR: b.send(make_control(MsgType::ERROR, t.hdr.epoch, "out of memory")); return finish();
            default: break;
        }
        TopRows wrong = answer;
        wrong.entries[0].token = 1;
        b.send(make_top(kCoordinator, t.hdr.epoch - 1, t.hdr.batch_id, wrong));  // old epoch
        b.send(make_top(kCoordinator, t.hdr.epoch, t.hdr.batch_id - 1, wrong));  // old batch
        b.send(make_top(kCoordinator, t.hdr.epoch, t.hdr.batch_id, answer));
        const Message ea = a.recv(), eb = b.recv();
        CHECK(ea.type() == MsgType::SEQ_END && parse_seq_end(eb.text()) == 0);
        a.ack(ea, Ack{{{0, {-1}, {}}, {1, {fault == Fault::KEEPS_SEQUENCE ? 1 : -1}, {}}}});
        b.ack(eb, Ack{{{2, {-1}, {}}}});
        finish();
    });
    {
        Cluster cluster(listener, kHashes, config());
        error = error_of([&] {
            Plan plan;
            plan.chunks = spread_evenly(3, cluster.wait_for_nodes(2, kWait));
            cluster.change_plan(plan);
            epoch = cluster.epoch();
            CHECK(cluster.step({{0, 0}, {0, 1}}, {5, 6}).entries == answer.entries);
            cluster.end_seq(0);
        });
        stop = true;
        worker.join();
    }
    return error;
}

static void faults_are_reported() {
    uint64_t epoch = 0;
    CHECK(run_with(Fault::NONE, epoch).empty());
    CHECK(epoch == 42);  // above the highest epoch any worker had seen
    CHECK(has(run_with(Fault::CLOSES, epoch), "lost node b: connection closed"));
    CHECK(has(run_with(Fault::GOES_SILENT, epoch), "lost node b: no heartbeat"));
    // Blame the node that died, not the one that reported it. If nobody died, the
    // network between the two is broken, and that must not hang either.
    CHECK(has(run_with(Fault::NEIGHBOUR_KNOWS_FIRST, epoch), "lost node b: connection closed"));
    CHECK(has(run_with(Fault::ONLY_UNREACHABLE, epoch), "node a failed: cannot send to node b"));
    CHECK(has(run_with(Fault::REPORTS_ERROR, epoch), "node b failed: out of memory"));
    CHECK(has(run_with(Fault::KEEPS_SEQUENCE, epoch), "node a did not clear sequence 0 in chunk 1"));
    CHECK(has(run_with(Fault::SKIPS_CHUNK, epoch), "node b did not load chunk 2"));
}

int main() {
    json_bodies();
    planner();
    what_to_rebuild();
    queue_blocks_and_closes();
    unsuitable_nodes_are_refused();
    faults_are_reported();
    std::puts("cluster: ok");
}
