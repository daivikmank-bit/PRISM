// Bounded queue between threads. A full queue blocks the producer; for a socket
// reader that in turn makes TCP slow the sender down.
#pragma once

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <utility>

namespace prism {

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t capacity) : capacity_(capacity) {}

    // False once the queue is closed; the item is then dropped.
    bool push(T item) {
        std::unique_lock<std::mutex> lock(mu_);
        not_full_.wait(lock, [&] { return closed_ || items_.size() < capacity_; });
        if (closed_) return false;
        items_.push_back(std::move(item));
        not_empty_.notify_one();
        return true;
    }
    // False on timeout, or when closed and empty.
    bool pop(T & out, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mu_);
        not_empty_.wait_for(lock, timeout, [&] { return closed_ || !items_.empty(); });
        if (items_.empty()) return false;
        out = std::move(items_.front());
        items_.pop_front();
        not_full_.notify_one();
        return true;
    }
    size_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return items_.size();
    }
    void close() {
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        not_full_.notify_all();
        not_empty_.notify_all();
    }

private:
    const size_t            capacity_;
    mutable std::mutex      mu_;
    std::condition_variable not_full_, not_empty_;
    std::deque<T>           items_;
    bool                    closed_ = false;
};

}  // namespace prism
