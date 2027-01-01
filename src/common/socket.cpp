#include "common/socket.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace prism {

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_errno(const std::string & what) {
    throw std::runtime_error(what + ": " + std::strerror(errno));
}

// Returns false on timeout. Errors and hang-ups count as ready: the next
// read or write reports them.
bool wait_for(int fd, short events, Clock::time_point deadline, const GiveUp & give_up = {}) {
    for (;;) {
        const auto left = std::max<long long>(0, std::chrono::duration_cast<Millis>(deadline - Clock::now()).count());
        pollfd p{fd, events, 0};
        const int r = ::poll(&p, 1, static_cast<int>(give_up ? std::min(left, 20LL) : left));
        if (r > 0) return true;
        if (r < 0 && errno != EINTR) throw_errno("poll");
        if (r == 0 && (!give_up || left == 0 || give_up())) return false;
    }
}

bool would_block() { return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR; }

void configure(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) throw_errno("fcntl");
    const int one = 1;
    if (::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) < 0) throw_errno("TCP_NODELAY");
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;  // a dead peer must be an error code, not SIGPIPE
#else
constexpr int kSendFlags = 0;             // macOS uses SO_NOSIGPIPE instead
#endif

}  // namespace

void Fd::reset() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

Connection::Connection(Fd fd) : fd_(std::move(fd)) { configure(fd_.get()); }

IoStatus Connection::send(const Message & msg, Millis timeout, const GiveUp & give_up) {
    const auto bytes    = encode(msg);
    const auto deadline = Clock::now() + timeout;
    size_t     sent     = 0;
    while (sent < bytes.size()) {
        const ssize_t n = ::send(fd_.get(), bytes.data() + sent, bytes.size() - sent, kSendFlags);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && would_block()) {
            if (!wait_for(fd_.get(), POLLOUT, deadline, give_up)) return IoStatus::TIMEOUT;
        } else {
            return IoStatus::CLOSED;
        }
    }
    return IoStatus::OK;
}

IoStatus Connection::recv(Message & out, Millis timeout) {
    const auto deadline = Clock::now() + timeout;
    uint8_t    chunk[64 * 1024];
    for (;;) {
        switch (decoder_.next(out)) {
            case FrameDecoder::Status::READY:     return IoStatus::OK;
            case FrameDecoder::Status::BAD:       return IoStatus::BAD_MESSAGE;
            case FrameDecoder::Status::NEED_MORE: break;
        }
        const ssize_t n = ::recv(fd_.get(), chunk, sizeof(chunk), 0);
        if (n > 0) {
            decoder_.feed(chunk, static_cast<size_t>(n));
        } else if (n < 0 && would_block()) {
            if (!wait_for(fd_.get(), POLLIN, deadline)) return IoStatus::TIMEOUT;
        } else {
            return IoStatus::CLOSED;
        }
    }
}

Listener::Listener(uint16_t port, const std::string & host) : fd_(::socket(AF_INET, SOCK_STREAM, 0)) {
    if (fd_.get() < 0) throw_errno("socket");
    const int one = 1;
    ::setsockopt(fd_.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        throw std::runtime_error("listen address must be an IPv4 address: " + host);
    }
    if (::bind(fd_.get(), reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) throw_errno("bind");
    if (::listen(fd_.get(), 16) < 0) throw_errno("listen");

    socklen_t len = sizeof(addr);
    if (::getsockname(fd_.get(), reinterpret_cast<sockaddr *>(&addr), &len) < 0) throw_errno("getsockname");
    port_ = ntohs(addr.sin_port);

    const int flags = ::fcntl(fd_.get(), F_GETFL, 0);
    if (flags < 0 || ::fcntl(fd_.get(), F_SETFL, flags | O_NONBLOCK) < 0) throw_errno("fcntl");
}

IoStatus Listener::accept(Fd & out, Millis timeout) {
    const auto deadline = Clock::now() + timeout;
    for (;;) {
        const int fd = ::accept(fd_.get(), nullptr, nullptr);
        if (fd >= 0) {
            out = Fd(fd);
            return IoStatus::OK;
        }
        if (!would_block() && errno != ECONNABORTED) throw_errno("accept");
        if (!wait_for(fd_.get(), POLLIN, deadline)) return IoStatus::TIMEOUT;
    }
}

Fd connect_to(const std::string & host, uint16_t port, Millis timeout, const GiveUp & give_up) {
    addrinfo hints{};
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo * found  = nullptr;
    const int  rc     = ::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &found);
    if (rc != 0) throw std::runtime_error("cannot resolve " + host + ": " + ::gai_strerror(rc));

    Fd fd(::socket(AF_INET, SOCK_STREAM, 0));
    if (fd.get() >= 0) configure(fd.get());
    const int r     = fd.get() < 0 ? -1 : ::connect(fd.get(), found->ai_addr, found->ai_addrlen);
    const int saved = errno;
    ::freeaddrinfo(found);
    errno = saved;
    if (r == 0) return fd;
    if (errno != EINPROGRESS) throw_errno("connect to " + host);

    if (!wait_for(fd.get(), POLLOUT, Clock::now() + timeout, give_up)) {
        throw std::runtime_error("connect to " + host + ": timed out");
    }
    int       err = 0;
    socklen_t len = sizeof(err);
    ::getsockopt(fd.get(), SOL_SOCKET, SO_ERROR, &err, &len);
    if (err != 0) {
        errno = err;
        throw_errno("connect to " + host);
    }
    return fd;
}

}  // namespace prism
