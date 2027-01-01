// Gates for weeks 1 and 2: 10,000 messages over TCP, then killed and frozen
// processes both detected.
#include "check.h"
#include "common/socket.h"
#include "coord/membership.h"

#include <csignal>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

using namespace prism;
using Clock = Membership::Clock;
static const Millis kWait(10000);

static void ten_thousand_messages() {
    constexpr int kCount = 10000;
    Listener      listener(0);
    std::thread   server([&] {
        Fd fd;
        CHECK(listener.accept(fd, kWait) == IoStatus::OK);
        Connection conn(std::move(fd));
        Message    m;
        while (conn.recv(m, kWait) == IoStatus::OK) {
            auto rows = m.floats();
            for (auto & x : rows) x = x * 2 + 1;
            CHECK(conn.send(make_rows(MsgType::ACT, 0, 1, m.hdr.batch_id, m.refs(), m.hdr.n_embd, rows), kWait) == IoStatus::OK);
        }
    });
    {
        Connection conn(connect_to("127.0.0.1", listener.port(), kWait));
        for (int i = 0; i < kCount; ++i) {
            // Every 500th message is far bigger than a socket buffer, which forces partial reads and writes.
            const uint32_t     width = i % 500 == 0 ? 500000 : 1 + i % 300;
            std::vector<float> rows(width, float(i));
            CHECK(conn.send(make_rows(MsgType::ACT, 0, 1, i, {{0, i}}, width, rows), kWait) == IoStatus::OK);
            Message m;
            CHECK(conn.recv(m, kWait) == IoStatus::OK);
            CHECK(m.hdr.batch_id == uint64_t(i) && m.floats() == std::vector<float>(width, float(i) * 2 + 1));
        }
    }
    server.join();
}

// A peer that stops reading must not block the sender for ever.
static void send_to_stuck_peer_times_out() {
    Listener   listener(0);
    Connection conn(connect_to("127.0.0.1", listener.port(), kWait));
    Fd         peer;
    CHECK(listener.accept(peer, kWait) == IoStatus::OK);
    const std::vector<float> rows(16 << 20);
    CHECK(conn.send(make_rows(MsgType::ACT, 0, 1, 0, {{0, 0}}, 16 << 20, rows), Millis(200)) == IoStatus::TIMEOUT);

    // Nor may it hold up a node that has better things to do by now.
    Connection again(connect_to("127.0.0.1", listener.port(), kWait));
    const auto t0      = Clock::now();
    const auto give_up = [&] { return Clock::now() - t0 > Millis(100); };
    CHECK(again.send(make_rows(MsgType::ACT, 0, 1, 0, {{0, 0}}, 16 << 20, rows), kWait, give_up) == IoStatus::TIMEOUT);
    CHECK(Clock::now() - t0 < Millis(2000));
}

static void membership_rules() {
    Membership m(Millis(500), 4);
    const auto t0 = Clock::now();
    m.join("a", t0);
    m.join("b", t0);
    CHECK(!m.heartbeat("stranger", t0));
    CHECK(m.sweep(t0 + Millis(1999)).empty());
    CHECK(m.heartbeat("a", t0 + Millis(1999)));
    CHECK(m.sweep(t0 + Millis(2000)) == std::vector<std::string>{"b"});
    CHECK(m.sweep(t0 + Millis(2001)).empty());       // reported once
    CHECK(!m.heartbeat("b", t0 + Millis(2002)));     // waking up is not enough
    m.join("b", t0 + Millis(2003));                  // HELLO is
    CHECK(m.alive().size() == 2);
    CHECK(m.disconnected("a") && !m.disconnected("a"));
}

enum class Death { SOCKET_CLOSED, SILENCE };

// Runs a child process that sends heartbeats, hits it with `sig` and reports how it was noticed.
static Death detect(int sig, long & ms) {
    const Millis interval(50);
    Listener     listener(0);
    const pid_t  pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        Connection conn(connect_to("127.0.0.1", listener.port(), kWait));
        while (conn.send(make_control(MsgType::HEARTBEAT, 1, "w"), kWait) == IoStatus::OK) std::this_thread::sleep_for(interval);
        ::_exit(0);
    }
    Fd fd;
    CHECK(listener.accept(fd, kWait) == IoStatus::OK);
    Connection conn(std::move(fd));
    Membership members(interval, 10);
    members.join("w", Clock::now());

    Message m;
    for (int i = 0; i < 5; ++i) {
        CHECK(conn.recv(m, kWait) == IoStatus::OK);
        CHECK(members.heartbeat(m.text(), Clock::now()));
    }
    CHECK(::kill(pid, sig) == 0);
    const auto hit = Clock::now();
    Death      how;
    for (;;) {
        const IoStatus s = conn.recv(m, Millis(10));
        if (s == IoStatus::OK) members.heartbeat(m.text(), Clock::now());
        if (s == IoStatus::CLOSED) { CHECK(members.disconnected("w")); how = Death::SOCKET_CLOSED; break; }
        if (!members.sweep(Clock::now()).empty()) { how = Death::SILENCE; break; }
        CHECK(Clock::now() - hit < kWait);
    }
    ms = long(std::chrono::duration_cast<Millis>(Clock::now() - hit).count());
    if (sig == SIGSTOP) {
        // The frozen node wakes up; its heartbeats must now be refused.
        ::kill(pid, SIGCONT);
        CHECK(conn.recv(m, kWait) == IoStatus::OK);
        CHECK(!members.heartbeat(m.text(), Clock::now()));
    }
    ::kill(pid, SIGKILL);
    ::waitpid(pid, nullptr, 0);
    CHECK(members.alive().empty());
    return how;
}

int main() {
    long killed = 0, frozen = 0;
    // Fork before any thread exists.
    CHECK(detect(SIGKILL, killed) == Death::SOCKET_CLOSED);
    CHECK(detect(SIGSTOP, frozen) == Death::SILENCE);
    membership_rules();
    send_to_stuck_peer_times_out();
    ten_thousand_messages();
    std::printf("network: ok (kill seen after %ld ms, freeze after %ld ms at 50 ms x 10)\n", killed, frozen);
}
