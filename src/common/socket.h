// Small RAII wrapper over blocking TCP sockets, with a deadline on every call.
#pragma once

#include "common/protocol.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>

namespace prism {

using Millis = std::chrono::milliseconds;

// Asked about every 20 ms while a call waits; true ends the call like a timeout.
using GiveUp = std::function<bool()>;

class Fd {
public:
    Fd() = default;
    explicit Fd(int fd) : fd_(fd) {}
    ~Fd() { reset(); }
    Fd(Fd && o) noexcept : fd_(std::exchange(o.fd_, -1)) {}
    Fd & operator=(Fd && o) noexcept {
        if (this != &o) { reset(); fd_ = std::exchange(o.fd_, -1); }
        return *this;
    }
    Fd(const Fd &) = delete;
    Fd & operator=(const Fd &) = delete;

    int  get() const { return fd_; }
    void reset();

private:
    int fd_ = -1;
};

enum class IoStatus { OK, TIMEOUT, CLOSED, BAD_MESSAGE };

class Connection {
public:
    explicit Connection(Fd fd);

    // The deadline matters: a peer that lost power never closes its socket, so
    // an unbounded send would block this node for ever. After any result other
    // than OK a send may be incomplete; close the connection.
    IoStatus send(const Message & msg, Millis timeout, const GiveUp & give_up = {});
    IoStatus recv(Message & out, Millis timeout);  // TIMEOUT is safe to retry

    const std::string & error() const { return decoder_.error(); }

private:
    Fd           fd_;
    FrameDecoder decoder_;
};

class Listener {
public:
    // Port 0 picks a free port. The default binds to loopback only; pass the
    // LAN address explicitly, because the protocol has no authentication.
    explicit Listener(uint16_t port, const std::string & host = "127.0.0.1");

    uint16_t port() const { return port_; }
    IoStatus accept(Fd & out, Millis timeout);

private:
    Fd       fd_;
    uint16_t port_ = 0;
};

Fd connect_to(const std::string & host, uint16_t port, Millis timeout, const GiveUp & give_up = {});  // throws on failure

}  // namespace prism
