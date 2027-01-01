#include "coord/scheduler.h"

#include <algorithm>

namespace prism {

static const std::chrono::milliseconds kIdle(50);

Scheduler::Scheduler(const SchedulerConfig & cfg, Pipeline pipeline, std::function<bool(int32_t)> is_end)
    : cfg_(cfg), pipeline_(std::move(pipeline)), is_end_(std::move(is_end)) {
    // Otherwise the generating requests could fill every batch and starve prompts.
    if (cfg.n_seq == 0 || cfg.n_batch < cfg.n_seq) throw std::invalid_argument("a batch must have room for at least one row per request");
    for (int32_t seq = int32_t(cfg.n_seq) - 1; seq >= 0; --seq) free_.push_back(seq);
}

std::shared_ptr<Stream> Scheduler::submit(Request request) {
    const size_t n = request.prompt.size();
    if (n == 0) throw std::invalid_argument("the prompt is empty");
    if (n > cfg_.n_ctx) {
        throw std::invalid_argument("the prompt has " + std::to_string(n) + " tokens; the limit is " + std::to_string(cfg_.n_ctx));
    }
    // The last token of an answer is never fed back, hence + 1.
    const uint32_t room = cfg_.n_ctx - uint32_t(n) + 1;
    request.max_tokens  = request.max_tokens == 0 ? room : std::min(request.max_tokens, room);

    auto       stream = std::make_shared<Stream>(size_t(request.max_tokens) + 1);
    const auto seed   = request.sampling;
    auto       job    = std::unique_ptr<Job>(new Job{std::move(request), stream, Sampler(seed)});

    std::lock_guard<std::mutex> lock(mu_);
    if (stop_) throw Stopped("the cluster is not serving");
    // Free sequences count as room: run() may not have picked up the queue yet.
    if (n_active_ + queue_.size() >= size_t(cfg_.n_seq) + cfg_.max_queue) throw Busy("too many requests are waiting");
    queue_.push_back(std::move(job));
    work_.notify_one();
    return stream;
}

Scheduler::Counts Scheduler::counts() const {
    std::lock_guard<std::mutex> lock(mu_);
    return {n_active_, queue_.size()};
}

void Scheduler::stop() {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
    work_.notify_one();
}

void Scheduler::run() {
    try {
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                if (active_.empty()) work_.wait_for(lock, kIdle, [&] { return stop_ || !queue_.empty(); });
                if (stop_) break;
            }
            admit();
            if (active_.empty()) pipeline_.idle();
            else                 step();
        }
    } catch (const std::exception & e) {
        fail_all(e.what());
        throw;
    }
    fail_all("the server is stopping");
}

void Scheduler::admit() {
    std::lock_guard<std::mutex> lock(mu_);
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const auto & j) { return j->stream->cancelled_.load(); }), queue_.end());
    while (!free_.empty() && !queue_.empty()) {
        auto job = std::move(queue_.front());
        queue_.pop_front();
        job->seq = free_.back();
        free_.pop_back();
        active_.push_back(std::move(job));
    }
    n_active_ = active_.size();
}

void Scheduler::step() {
    std::vector<TokenRef>                  refs;
    std::vector<int32_t>                   tokens;
    std::vector<std::pair<Job *, TokenRef>> expected;  // one logits row per job in the batch

    const auto add = [&](Job & job, const int32_t * from, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            refs.push_back({job.seq, int32_t(job.n_in++)});
            tokens.push_back(from[i]);
        }
        expected.push_back({&job, refs.back()});
    };
    // Running answers first, so a long prompt slows them down but never stops them.
    for (auto & job : active_) {
        if (job->last >= 0) add(*job, &job->last, 1);
    }
    for (auto & job : active_) {
        const uint32_t left = job->last >= 0 ? 0 : uint32_t(job->request.prompt.size()) - job->n_in;
        const uint32_t n    = std::min(left, cfg_.n_batch - uint32_t(refs.size()));
        if (n > 0) add(*job, job->request.prompt.data() + job->n_in, n);
    }

    const TopRows top = pipeline_.step(refs, tokens);
    if (top.k == 0 || top.refs.size() != expected.size() || top.entries.size() != top.refs.size() * top.k) {
        throw std::runtime_error("the pipeline returned the wrong number of logits");
    }
    std::vector<int32_t> ended;
    for (auto & [job, ref] : expected) {
        const auto row = std::find(top.refs.begin(), top.refs.end(), ref);
        if (row == top.refs.end()) throw std::runtime_error("the logits are for the wrong position");
        const bool in_prompt = job->n_in < job->request.prompt.size();
        if (!in_prompt && accept(*job, top, size_t(row - top.refs.begin()))) ended.push_back(job->seq);
    }
    // Includes requests that were cancelled but had no row in this batch.
    for (const auto & job : active_) {
        if (job->stream->cancelled_ && std::find(ended.begin(), ended.end(), job->seq) == ended.end()) ended.push_back(job->seq);
    }
    // Forget them all before end_seq(), which can throw: fail_all() must not
    // reach a request that already has its complete answer.
    active_.erase(std::remove_if(active_.begin(), active_.end(), [&](const auto & j) {
        return std::find(ended.begin(), ended.end(), j->seq) != ended.end();
    }), active_.end());
    for (const int32_t seq : ended) {
        pipeline_.end_seq(seq);  // the ID may be used again only after every node has cleared it
        free_.push_back(seq);
    }
    std::lock_guard<std::mutex> lock(mu_);
    n_active_ = active_.size();
}

bool Scheduler::accept(Job & job, const TopRows & top, size_t row) {
    const TokenLogit t = job.sampler.pick(top.entries.data() + row * top.k, top.k);
    if (is_end_(t.token)) {
        job.stream->events_.push({Stream::Event::Kind::DONE, {}, "stop"});
        return true;
    }
    job.last = t.token;
    ++job.n_out;
    job.stream->events_.push({Stream::Event::Kind::TOKEN, t, ""});
    if (job.n_out < job.request.max_tokens) return false;  // submit() made sure this fits the context
    job.stream->events_.push({Stream::Event::Kind::DONE, {}, "length"});
    return true;
}

void Scheduler::fail_all(const std::string & why) {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
    for (auto & job : active_) job->stream->events_.push({Stream::Event::Kind::FAILED, {}, why});
    for (auto & job : queue_) job->stream->events_.push({Stream::Event::Kind::FAILED, {}, why});
    active_.clear();
    queue_.clear();
    n_active_ = 0;
}

}  // namespace prism
