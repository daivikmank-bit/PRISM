// The scheduler and sampler on a fake model. Its next token depends on every
// token of the sequence so far, so any mix-up between requests changes answers.
#include "check.h"
#include "coord/scheduler.h"

#include <algorithm>
#include <map>
#include <set>
#include <thread>

using namespace prism;
using Kind = Stream::Event::Kind;

static const std::chrono::milliseconds kWait(10000);
static const int32_t                   kVocab = 1000, kEnd = 0;

static TopRows fake_logits(const std::vector<int32_t> & history) {
    uint64_t h = 1469598103934665603ull;
    for (const int32_t t : history) h = (h ^ uint64_t(t)) * 1099511628211ull;
    TopRows top;
    top.k = 3;
    for (int i = 0; i < 3; ++i) top.entries.push_back({int32_t((h >> 20) % kVocab + i) % kVocab, 3.0f - float(i)});
    return top;
}

struct FakeModel {
    std::map<int32_t, std::vector<int32_t>> history;
    size_t                                  n_batch, biggest = 0, most_seqs = 0, steps = 0, fail_at = 0, idles = 0;
    std::function<void()>                   before_step = [] {};

    explicit FakeModel(size_t batch) : n_batch(batch) {}

    TopRows step(const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens) {
        before_step();
        if (++steps == fail_at) throw std::runtime_error("lost node b");
        CHECK(!refs.empty() && refs.size() <= n_batch && refs.size() == tokens.size());
        biggest = std::max(biggest, refs.size());
        std::map<int32_t, TokenRef> last;
        for (size_t i = 0; i < refs.size(); ++i) {
            auto & h = history[refs[i].seq];
            CHECK(refs[i].pos == int32_t(h.size()));  // the same rule as Stage::decode
            h.push_back(tokens[i]);
            last[refs[i].seq] = refs[i];
        }
        most_seqs = std::max(most_seqs, last.size());
        TopRows out;
        out.k = 3;
        for (const auto & [seq, ref] : last) {
            const TopRows one = fake_logits(history[seq]);
            out.refs.push_back(ref);
            out.entries.insert(out.entries.end(), one.entries.begin(), one.entries.end());
        }
        return out;
    }
    Pipeline pipeline() {
        return {[this](const auto & r, const auto & t) { return step(r, t); }, [this](int32_t seq) { CHECK(history.erase(seq) == 1); },
                [this] { ++idles; }};
    }
};

struct Answer {
    std::vector<int32_t> tokens;
    Kind                 kind = Kind::TOKEN;
    std::string          text;
    bool operator==(const Answer & o) const { return tokens == o.tokens && kind == o.kind && text == o.text; }
};

static Answer read_all(Stream & s) {
    Answer        a;
    Stream::Event e;
    while (a.kind == Kind::TOKEN) {
        CHECK(s.next(e, kWait));
        if (e.kind == Kind::TOKEN) a.tokens.push_back(e.token.token);
        a.kind = e.kind;
        a.text = e.text;
    }
    CHECK(!s.next(e, std::chrono::milliseconds(0)));
    return a;
}

// What a request must get, worked out without the scheduler.
static Answer alone(const Request & r, uint32_t n_ctx) {
    Answer  a{{}, Kind::DONE, "length"};
    auto    history = r.prompt;
    Sampler sampler(r.sampling);
    while ((r.max_tokens == 0 || a.tokens.size() < r.max_tokens) && history.size() <= n_ctx) {
        const int32_t t = sampler.pick(fake_logits(history).entries.data(), 3).token;
        if (t == kEnd) { a.text = "stop"; break; }
        a.tokens.push_back(t);
        history.push_back(t);
    }
    return a;
}

static Request request(uint64_t i, uint32_t max_tokens) {
    Request r;
    for (uint64_t k = 0; k < 1 + i * 7 % 60; ++k) r.prompt.push_back(int32_t((i * 31 + k * 17) % kVocab));
    r.max_tokens           = max_tokens;
    r.sampling.temperature = i % 2 ? 0.8f : 0.0f;
    r.sampling.seed        = i;
    return r;
}

static bool is_end(int32_t t) { return t == kEnd; }

static void many_users_get_their_own_answers() {
    const SchedulerConfig cfg{4, 200, 16, 1000};
    FakeModel             model(cfg.n_batch);
    Scheduler             s(cfg, model.pipeline(), is_end);
    std::atomic<int>      ended{0};
    std::vector<std::thread> users;
    for (uint64_t u = 0; u < 6; ++u) {
        users.emplace_back([&, u] {
            for (uint64_t i = u; i < 300; i += 6) {
                const Request r    = request(i, i % 10 == 0 ? 0 : uint32_t(1 + i % 40));
                const Answer  got  = read_all(*s.submit(r));
                const Answer  want = alone(r, cfg.n_ctx);
                CHECK(got == want);
                ended += want.text == "stop";
            }
        });
    }
    std::thread runner([&] { s.run(); });
    for (auto & t : users) t.join();
    s.stop();
    runner.join();
    CHECK(ended > 0 && ended < 300);  // both ways of finishing were seen
    CHECK(model.most_seqs == 4 && model.biggest == 16);
    CHECK(model.history.empty());     // every sequence was cleared
    CHECK(throws([&] { s.submit(request(1, 1)); }));
}

template <typename E>
static bool refused(Scheduler & s, const Request & r) {
    try { s.submit(r); } catch (const E &) { return true; }
    return false;
}

static void limits() {
    const SchedulerConfig cfg{2, 64, 8, 3};
    FakeModel             model(cfg.n_batch);
    Scheduler             s(cfg, model.pipeline(), is_end);
    Request               r = request(0, 5);
    r.prompt.clear();
    CHECK(refused<std::invalid_argument>(s, r));
    r.prompt.assign(65, 1);
    CHECK(refused<std::invalid_argument>(s, r));
    r.prompt.assign(64, 1);  // exactly full: one token can still be produced

    std::vector<std::shared_ptr<Stream>> streams;
    for (int i = 0; i < 5; ++i) streams.push_back(s.submit(r));  // 2 running + 3 waiting
    CHECK(refused<Busy>(s, r));
    CHECK(s.counts().queued == 5);
    std::thread runner([&] { s.run(); });
    for (auto & st : streams) CHECK(read_all(*st).tokens.size() == 1);
    read_all(*s.submit(r));  // there is room again
    s.stop();
    runner.join();
    CHECK(throws([&] { Scheduler bad({8, 64, 7, 0}, model.pipeline(), is_end); }));
}

static void cancelling_frees_the_sequence() {
    const SchedulerConfig cfg{1, 1u << 20, 8, 4};
    FakeModel             model(cfg.n_batch);
    Scheduler             s(cfg, model.pipeline(), [](int32_t) { return false; });
    auto                  endless = s.submit(request(0, 0)), waiting = s.submit(request(1, 0)), last = s.submit(request(2, 3));
    std::thread           runner([&] { s.run(); });
    Stream::Event         e;
    CHECK(endless->next(e, kWait) && e.kind == Kind::TOKEN);
    waiting->cancel();
    endless->cancel();
    CHECK(read_all(*last).tokens.size() == 3);
    while (s.counts().active > 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    s.stop();
    runner.join();
    CHECK(model.history.empty());
}

static void failure_reaches_every_request() {
    const SchedulerConfig cfg{2, 4096, 8, 4};
    FakeModel             model(cfg.n_batch);
    model.fail_at = 20;
    Scheduler s(cfg, model.pipeline(), [](int32_t) { return false; });
    auto      quick = s.submit(request(0, 2));
    std::vector<std::shared_ptr<Stream>> rest;
    for (int i = 0; i < 4; ++i) rest.push_back(s.submit(request(0, 0)));
    std::string error;
    try { s.run(); } catch (const std::exception & e) { error = e.what(); }
    CHECK(error == "lost node b");
    CHECK(read_all(*quick).kind == Kind::DONE);  // it was complete before the failure
    for (auto & st : rest) {
        const Answer a = read_all(*st);
        CHECK(a.kind == Kind::FAILED && a.text == "lost node b");
    }
    CHECK(refused<Stopped>(s, request(0, 1)));
}

// Two answers end in the same step and the first SEQ_END fails. Neither stream
// has room for another event, so this would hang if one were sent.
static void failure_while_clearing() {
    const SchedulerConfig cfg{2, 64, 8, 0};
    FakeModel             model(cfg.n_batch);
    Pipeline              p = model.pipeline();
    p.end_seq = [](int32_t) { throw std::runtime_error("lost node a"); };
    Scheduler s(cfg, p, [](int32_t) { return false; });
    auto      a = s.submit(request(0, 1)), b = s.submit(request(0, 1));
    CHECK(throws([&] { s.run(); }));
    CHECK(read_all(*a).kind == Kind::DONE && read_all(*b).kind == Kind::DONE);
}

static void idle_finds_a_dead_node() {
    FakeModel model(8);
    Pipeline  p = model.pipeline();
    int       n = 0;
    p.idle = [&] { if (++n == 3) throw std::runtime_error("lost node a"); };
    Scheduler s({2, 64, 8, 0}, p, is_end);
    CHECK(throws([&] { s.run(); }) && n == 3);
}

static void sampling() {
    const std::vector<TokenLogit> best = {{7, 2.0f}, {3, 1.0f}, {9, 0.0f}, {4, -1.0f}};
    const auto draw = [&](Sampling cfg, int n) {
        Sampler                s(cfg);
        std::map<int32_t, int> seen;
        for (int i = 0; i < n; ++i) ++seen[s.pick(best.data(), 4).token];
        return seen;
    };
    CHECK(draw({0.0f, 64, 1.0f, 1}, 100)[7] == 100);
    CHECK(draw({1.0f, 1, 1.0f, 1}, 100)[7] == 100);
    CHECK(draw({1.0f, 64, 0.0f, 1}, 100)[7] == 100);
    CHECK(draw({1.0f, 64, 0.7f, 1}, 1000).size() == 2);  // 0.64 is not enough, 0.64 + 0.24 is
    CHECK(draw({1.0f, 64, 1.0f, 5}, 1000) == draw({1.0f, 64, 1.0f, 5}, 1000));
    CHECK(draw({1.0f, 64, 1.0f, 5}, 1000) != draw({1.0f, 64, 1.0f, 6}, 1000));
    const auto   seen  = draw({1.0f, 64, 1.0f, 2}, 100000);
    const double want[] = {0.6439, 0.2369, 0.0871, 0.0321};
    for (int i = 0; i < 4; ++i) CHECK(std::abs(seen.at(best[size_t(i)].token) / 100000.0 - want[i]) < 0.01);
}

int main() {
    sampling();
    many_users_get_their_own_answers();
    limits();
    cancelling_frees_the_sequence();
    failure_reaches_every_request();
    failure_while_clearing();
    idle_finds_a_dead_node();
    std::puts("scheduler: ok");
}
