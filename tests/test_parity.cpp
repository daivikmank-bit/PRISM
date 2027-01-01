// test_parity FULL.gguf SHARD_DIR N_CHUNKS [THREADS]
// Gates for weeks 3 and 8, in one process: a split model matches the full one,
// and a destroyed stage can be rebuilt from the activation log.
#include "check.h"
#include "worker/activation_log.h"
#include "worker/stage.h"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

using namespace prism;

static const int kSeqs = 3, kSteps = 64, kKillAt = 32;

static int g_threads = 2;

static StageConfig config() {
    StageConfig c;
    c.n_seq = kSeqs;
    c.n_ctx_per_seq = 256;
    c.n_batch = 256;
    c.n_threads = g_threads;
    return c;
}

struct Pipeline {
    std::string                         dir;
    std::vector<std::unique_ptr<Stage>> stages;
    std::vector<ActivationLog>          logs;  // logs[i]: what stage i sent to stage i + 1

    Pipeline(const std::string & d, int n) : dir(d) {
        for (int i = 0; i < n; ++i) stages.push_back(load(i, n));
        logs.assign(n - 1, ActivationLog(stages[0]->n_embd()));
    }
    std::unique_ptr<Stage> load(int i, int n) const {
        char name[32];
        std::snprintf(name, sizeof(name), "/chunk-%02d.gguf", i);
        return std::make_unique<Stage>(dir + name, i == 0 ? StageRole::FIRST : i == n - 1 ? StageRole::LAST : StageRole::MIDDLE, config());
    }
    // Runs stages [0, upto); a smaller `upto` imitates a crash part-way down the pipeline.
    Output run(const Batch & in, size_t upto) {
        Batch  cur = in;
        Output out;
        for (size_t i = 0; i < upto; ++i) {
            out = stages[i]->decode(cur);
            if (i + 1 < stages.size()) logs[i].append(out.refs, out.rows);
            cur = Batch{out.refs, {}, out.rows};
        }
        return out;
    }
    Output run(const Batch & in) { return run(in, stages.size()); }
};

enum class Replay { FULL_LOG, LAST_ONLY, NONE };

// Destroys stage `dead` and rebuilds it from the log of the stage before it.
// The controls replay the same positions with activations missing (zeroed), so
// they imitate a recovery bug that position checks alone cannot see.
static void rebuild(Pipeline & p, size_t dead, Replay how, int piece) {
    p.stages[dead].reset();
    p.stages[dead] = p.load(int(dead), int(p.stages.size()));
    const ActivationLog & log   = p.logs[dead - 1];
    const size_t          width = p.stages[dead]->n_embd();
    for (int seq = 0; seq < kSeqs; ++seq) {
        const int end = log.last_pos(seq) + 1;
        for (int pos = 0; pos < end; pos += piece) {
            const int n = std::min(piece, end - pos);
            Batch     b;
            for (int k = 0; k < n; ++k) b.refs.push_back({seq, pos + k});
            b.embd = log.read(seq, pos, n);
            if (how != Replay::FULL_LOG) {
                const bool keep_last = how == Replay::LAST_ONLY && pos + n == end;
                std::fill(b.embd.begin(), b.embd.end() - (keep_last ? std::ptrdiff_t(width) : 0), 0.0f);
            }
            // Surviving later stages already have this output, so it is not sent on.
            // It does refill the outgoing log that died with the stage.
            const Output out = p.stages[dead]->decode(b);
            if (dead < p.logs.size()) p.logs[dead].append(out.refs, out.rows);
        }
    }
}

static int argmax(const float * row, uint32_t n) { return int(std::max_element(row, row + n) - row); }

struct Score {
    int    rows = 0, identical = 0, same_token = 0;
    double max_diff = 0;
};

static void compare(const Output & a, const Output & b, Score & s) {
    CHECK(a.refs == b.refs && a.width == b.width);
    for (size_t i = 0; i < a.refs.size(); ++i) {
        const float *x = a.rows.data() + i * a.width, *y = b.rows.data() + i * b.width;
        ++s.rows;
        s.identical += std::memcmp(x, y, a.width * sizeof(float)) == 0;
        s.same_token += argmax(x, a.width) == argmax(y, a.width);
        for (uint32_t k = 0; k < a.width; ++k) s.max_diff = std::max(s.max_diff, double(std::fabs(x[k] - y[k])));
    }
}

// 7, 52 and 97 tokens: llama.cpp changes algorithm at 8 and at 64 rows.
static Batch prompts() {
    Batch b;
    for (int seq = 0; seq < kSeqs; ++seq) {
        for (int pos = 0; pos < 7 + 45 * seq; ++pos) {
            b.refs.push_back({seq, pos});
            b.tokens.push_back((seq * 97 + pos * 31 + 5) % 512);
        }
    }
    return b;
}

static Batch next_batch(const Output & logits) {
    Batch b;
    for (size_t i = 0; i < logits.refs.size(); ++i) {
        b.refs.push_back({logits.refs[i].seq, logits.refs[i].pos + 1});
        b.tokens.push_back(argmax(logits.rows.data() + i * logits.width, logits.width));
    }
    return b;
}

struct Scenario {
    const char * name;
    size_t       dead;       // 0 = nothing dies
    size_t       dead_count;
    Replay       how;
    int          piece;
};

// The uninterrupted run every scenario is compared with.
struct Reference {
    std::vector<Batch>  in;
    std::vector<Output> out;

    explicit Reference(const std::string & full) {
        Stage model(full, StageRole::FULL, config());
        Batch next = prompts();
        for (int step = 0; step < kSteps; ++step) {
            in.push_back(next);
            out.push_back(model.decode(next));
            next = next_batch(out.back());
        }
    }
    // Last position the coordinator has logits for just before `step`.
    int committed(int seq, int step) const {
        for (const auto & ref : out[step - 1].refs) if (ref.seq == seq) return ref.pos;
        CHECK(false);
        return -1;
    }
};

// The pipeline is fed the reference's tokens, so one wrong token cannot hide later differences.
static Score run(const Reference & reference, const std::string & dir, int n, const Scenario & sc) {
    Pipeline pipe(dir, n);
    Score    before, after;
    for (int step = 0; step < kSteps; ++step) {
        const Batch & in = reference.in[step];
        if (sc.dead != 0 && step == kKillAt) {
            // The crash hits mid-step: earlier stages have already processed this batch.
            std::vector<int32_t> committed;
            for (int seq = 0; seq < kSeqs; ++seq) committed.push_back(reference.committed(seq, step));
            pipe.run(in, sc.dead);
            CHECK(pipe.stages[0]->last_pos(0) == committed[0] + 1);
            for (int seq = 0; seq < kSeqs; ++seq) {
                for (size_t i = 0; i < pipe.stages.size(); ++i) {
                    if (i < sc.dead || i >= sc.dead + sc.dead_count) pipe.stages[i]->trim(seq, committed[seq]);
                }
                for (auto & log : pipe.logs) log.trim(seq, committed[seq]);
            }
            for (size_t i = sc.dead; i < sc.dead + sc.dead_count && i < pipe.logs.size(); ++i) {
                for (int seq = 0; seq < kSeqs; ++seq) pipe.logs[i].clear(seq);  // lost with the node
            }
            for (size_t i = 0; i < sc.dead_count; ++i) rebuild(pipe, sc.dead + i, sc.how, sc.piece);
            for (auto & s : pipe.stages) {
                for (int seq = 0; seq < kSeqs; ++seq) CHECK(s->last_pos(seq) == committed[seq]);
            }
        }
        compare(reference.out[step], pipe.run(in), step < kKillAt ? before : after);
    }
    const Score & s = after;
    std::printf("  %-34s before %3d/%3d identical | after %3d/%3d identical, %3d/%3d tokens, max diff %.3g\n", sc.name,
                before.identical, before.rows, s.identical, s.rows, s.same_token, s.rows, s.max_diff);
    CHECK(before.identical == before.rows);
    return s;
}

// A request must get the same bits whoever shares its batch. Recovery replays one
// request at a time and may regroup them, so exact recovery depends on this.
static void batch_shape_does_not_matter(const std::string & full, const Reference & reference) {
    Stage alone(full, StageRole::FULL, config());
    Score s;
    for (int seq = 0; seq < kSeqs; ++seq) {
        for (int step = 0; step < 8; ++step) {
            Batch mine;
            for (size_t i = 0; i < reference.in[step].refs.size(); ++i) {
                if (reference.in[step].refs[i].seq != seq) continue;
                mine.refs.push_back(reference.in[step].refs[i]);
                mine.tokens.push_back(reference.in[step].tokens[i]);
            }
            const Output & all = reference.out[step];
            Output         want;
            want.width = all.width;
            for (size_t i = 0; i < all.refs.size(); ++i) {
                if (all.refs[i].seq != seq) continue;
                want.refs.push_back(all.refs[i]);
                want.rows.assign(all.rows.begin() + std::ptrdiff_t(i * all.width), all.rows.begin() + std::ptrdiff_t((i + 1) * all.width));
            }
            compare(want, alone.decode(mine), s);
        }
    }
    std::printf("  %-34s %d/%d identical\n", "alone vs sharing a batch", s.identical, s.rows);
    CHECK(s.identical == s.rows);
}

int main(int argc, char ** argv) {
    CHECK(argc == 4 || argc == 5);
    const std::string full = argv[1], dir = argv[2];
    const int         n = std::atoi(argv[3]);
    CHECK(n >= 3);
    if (argc > 4) g_threads = std::atoi(argv[4]);
    CHECK(g_threads >= 1);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);

    const auto      t0 = std::chrono::steady_clock::now();
    const Reference reference(full);
    batch_shape_does_not_matter(full, reference);
    const Score split = run(reference, dir, n, {"split, nothing dies", 0, 0, Replay::NONE, 0});
    CHECK(split.identical == split.rows);

    const std::vector<Scenario> recoveries = {
        {"middle dies, replay at once", 1, 1, Replay::FULL_LOG, 128},
        {"middle dies, replay in 5s", 1, 1, Replay::FULL_LOG, 5},
        {"last dies, replay in 5s", size_t(n - 1), 1, Replay::FULL_LOG, 5},
        {"middle and last die together", size_t(n - 2), 2, Replay::FULL_LOG, 5},
    };
    for (const auto & sc : recoveries) {
        const Score s = run(reference, dir, n, sc);
        CHECK(s.identical == s.rows);
    }
    // Without these, a test that cannot see a bad recovery would look like a pass.
    for (const auto & sc : {Scenario{"CONTROL last activation only", 1, 1, Replay::LAST_ONLY, 128},
                            Scenario{"CONTROL no replay", 1, 1, Replay::NONE, 128}}) {
        const Score s = run(reference, dir, n, sc);
        // Logits, not tokens: the 1.5B model still picks every right token after
        // these broken recoveries, with logits that are off by as much as 4.
        CHECK(s.identical == 0);
    }
    std::printf("parity: ok (%.1f s)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}
