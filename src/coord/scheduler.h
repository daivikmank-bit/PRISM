// Runs many requests at once: every step puts one batch with rows from all
// active requests through the pipeline (plan section 6). One group for now;
// overlapping groups are plan week 7.
#pragma once

#include "common/protocol.h"
#include "common/queue.h"
#include "coord/sampler.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace prism {

struct Request {
    std::vector<int32_t> prompt;
    uint32_t             max_tokens = 0;  // 0 = until the context is full
    Sampling             sampling;
};

// The answer to one request, as it is produced. Used by the thread that
// submitted the request.
class Stream {
public:
    struct Event {
        enum class Kind { TOKEN, DONE, FAILED } kind = Kind::FAILED;
        TokenLogit  token{};
        std::string text;  // DONE: "stop" or "length"; FAILED: what went wrong
    };

    explicit Stream(size_t capacity) : events_(capacity) {}
    // False on timeout. Nothing follows DONE or FAILED.
    bool next(Event & out, std::chrono::milliseconds timeout) { return events_.pop(out, timeout); }
    // The client has gone. Its sequence is freed at the next step boundary.
    void cancel() { cancelled_ = true; }

private:
    friend class Scheduler;
    BoundedQueue<Event> events_;  // has room for the whole answer, so a slow client never blocks the scheduler
    std::atomic<bool>   cancelled_{false};
};

struct SchedulerConfig {
    uint32_t n_seq     = 8;    // most requests running at once
    uint32_t n_ctx     = 2048; // tokens per request, prompt included
    uint32_t n_batch   = 128;  // most rows in one step
    uint32_t max_queue = 16;   // requests waiting for a free sequence
};

// How the scheduler drives the model. Called only from Scheduler::run().
struct Pipeline {
    // Returns logits for the last row of each sequence in the batch.
    std::function<TopRows(const std::vector<TokenRef> &, const std::vector<int32_t> &)> step;
    std::function<void(int32_t seq)> end_seq;
    std::function<void()>            idle;  // called regularly while there is no work
};

struct Busy : std::runtime_error { using std::runtime_error::runtime_error; };     // queue full, try later
struct Stopped : std::runtime_error { using std::runtime_error::runtime_error; };  // no longer serving

class Scheduler {
public:
    struct Counts {
        size_t   active = 0, queued = 0;
        uint64_t done = 0, cancelled = 0, refused = 0;  // since the start; refused: the queue was full
        uint64_t tokens_in = 0, tokens_out = 0;         // prompt tokens read, answer tokens produced
    };

    Scheduler(const SchedulerConfig & cfg, Pipeline pipeline, std::function<bool(int32_t)> is_end);

    // Any thread. Throws std::invalid_argument, Busy or Stopped.
    std::shared_ptr<Stream> submit(Request request);
    Counts                  counts() const;
    const SchedulerConfig & config() const { return cfg_; }
    void                    stop();

    // Works until stop(). If the pipeline fails, every request is told and the
    // error is thrown on.
    void run();

private:
    struct Job {
        Request                 request;
        std::shared_ptr<Stream> stream;
        Sampler                 sampler;
        int32_t                 seq   = -1;
        uint32_t                n_in  = 0;   // tokens already in the model; also the next position
        uint32_t                n_out = 0;
        int32_t                 last  = -1;  // newest sampled token, not in the model yet
    };

    void admit();
    void step();
    bool accept(Job & job, const TopRows & top, size_t row);  // true when the answer is complete
    void fail_all(const std::string & why);

    const SchedulerConfig              cfg_;
    const Pipeline                     pipeline_;
    const std::function<bool(int32_t)> is_end_;

    mutable std::mutex               mu_;  // guards the members below; never held during a step
    std::condition_variable          work_;
    std::deque<std::unique_ptr<Job>> queue_;
    Counts                           counts_;
    bool                             stop_     = false;

    std::vector<std::unique_ptr<Job>> active_;  // in order of admission; run() only
    std::vector<int32_t>              free_;    // unused sequence IDs; run() only
};

}  // namespace prism
