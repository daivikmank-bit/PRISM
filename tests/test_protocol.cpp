#include "check.h"
#include "common/protocol.h"
#include "worker/activation_log.h"

#include <cmath>
#include <random>
#include <stdexcept>

using namespace prism;
using Status = FrameDecoder::Status;

static Message sample(std::mt19937 & rng, uint64_t id) {
    const uint32_t        n = rng() % 5, width = 1 + rng() % 64;
    std::vector<TokenRef> refs;
    std::vector<float>    rows(n * width);
    for (uint32_t i = 0; i < n; ++i) refs.push_back({int32_t(rng() % 8), int32_t(rng() % 2048)});
    for (auto & x : rows) x = float(rng()) / 1e6f;
    return make_rows(MsgType::ACT, uint16_t(rng() % 8), 7, id, refs, width, rows);
}

static Status decode_all(const std::vector<uint8_t> & bytes) {
    FrameDecoder d;
    d.feed(bytes.data(), bytes.size());
    Message m;
    return d.next(m);
}

static void random_split_points() {
    std::mt19937         rng(1);
    std::vector<Message> sent;
    std::vector<uint8_t> stream;
    for (uint64_t i = 0; i < 2000; ++i) {
        sent.push_back(sample(rng, i));
        const auto bytes = encode(sent.back());
        stream.insert(stream.end(), bytes.begin(), bytes.end());
    }
    FrameDecoder d;
    size_t       got = 0;
    for (size_t off = 0; off < stream.size();) {
        const size_t n = std::min<size_t>(1 + rng() % 700, stream.size() - off);
        d.feed(stream.data() + off, n);
        off += n;
        Message m;
        while (d.next(m) == Status::READY) {
            CHECK(got < sent.size());
            CHECK(m.hdr.batch_id == got && m.hdr.dst_chunk == sent[got].hdr.dst_chunk && m.hdr.epoch == 7);
            CHECK(m.refs() == sent[got].refs() && m.floats() == sent[got].floats());
            ++got;
        }
        CHECK(d.error().empty());
    }
    CHECK(got == sent.size());
}

// Any flipped bit, header included, must be noticed. A corrupt length may leave
// the decoder waiting for more bytes, but it must never yield a message.
static void every_bit_flip_is_caught() {
    const auto good = encode(make_rows(MsgType::ACT, 2, 3, 4, {{0, 1}, {1, 9}}, 3, {1, 2, 3, 4, 5, 6}));
    CHECK(decode_all(good) == Status::READY);
    for (size_t bit = 0; bit < good.size() * 8; ++bit) {
        auto bad = good;
        bad[bit / 8] ^= uint8_t(1u << (bit % 8));
        CHECK(decode_all(bad) != Status::READY);
    }
}

static void random_garbage_never_crashes() {
    std::mt19937 rng(2);
    for (int i = 0; i < 20000; ++i) {
        auto bytes = encode(sample(rng, 0));
        for (int k = 0; k < 4; ++k) bytes[rng() % bytes.size()] = uint8_t(rng());
        decode_all(bytes);
    }
}

static void hostile_header_is_refused_before_buffering() {
    Header h;
    h.type     = uint8_t(MsgType::PLAN);
    h.data_len = 0xFFFFFFFF;
    const auto * p = reinterpret_cast<const uint8_t *>(&h);
    CHECK(decode_all({p, p + sizeof(h)}) == Status::BAD);

    // n_tokens claims more rows than the payload holds
    Message m      = make_rows(MsgType::ACT, 0, 1, 1, {{0, 0}}, 2, {1, 2});
    m.hdr.n_tokens = 1000;
    CHECK(decode_all(encode(m)) == Status::BAD);
}

static void bad_stream_stays_bad() {
    FrameDecoder               d;
    const std::vector<uint8_t> junk(100, 0xAB);
    d.feed(junk.data(), junk.size());
    Message m;
    CHECK(d.next(m) == Status::BAD);
    const auto good = encode(make_control(MsgType::HELLO, 0));
    d.feed(good.data(), good.size());
    CHECK(d.next(m) == Status::BAD);
}

static void top_k() {
    const std::vector<TokenRef> refs = {{0, 4}, {2, 9}};
    // Equal logits must come out in token order, as a plain search for the maximum would find them.
    const TopRows top = top_rows(refs, 5, {1, 7, 3, 7, 2, -1, -2, -3, -1, -5}, 3);
    CHECK(top.entries == (std::vector<TokenLogit>{{1, 7}, {3, 7}, {2, 3}, {0, -1}, {3, -1}, {1, -2}}));
    CHECK(top_rows(refs, 2, {1, 2, 3, 4}, 64).k == 2);
    CHECK(throws([&] { top_rows({{0, 0}}, 2, {1, std::nanf("")}, 1); }));

    const auto   bytes = encode(make_top(kCoordinator, 3, 8, top));
    FrameDecoder d;
    Message      m;
    d.feed(bytes.data(), bytes.size());
    CHECK(d.next(m) == FrameDecoder::Status::READY);
    CHECK(m.top().refs == refs && m.top().k == 3 && m.top().entries == top.entries);
    CHECK(throws([&] { m.floats(); }));  // pairs must never be read as plain logits
    CHECK(throws([&] { make_rows(MsgType::LOGITS, 0, 1, 1, refs, 1, {1, 2}).top(); }));
}

static void epochs() {
    EpochGate g(5);
    CHECK(g.check(4) == EpochGate::Verdict::STALE);
    CHECK(g.check(5) == EpochGate::Verdict::ACCEPT);
    CHECK(g.check(6) == EpochGate::Verdict::FUTURE);
    CHECK(!g.advance(5) && !g.advance(1) && g.current() == 5);
    CHECK(g.advance(6) && g.check(5) == EpochGate::Verdict::STALE);
}

static void activation_log() {
    ActivationLog log(2);
    log.append({{0, 0}, {1, 0}, {0, 1}}, {1, 2, 10, 20, 3, 4});
    CHECK(log.last_pos(0) == 1 && log.last_pos(1) == 0 && log.last_pos(2) == -1);
    CHECK((log.read(0, 0, 2) == std::vector<float>{1, 2, 3, 4}));
    CHECK(throws([&] { log.append({{1, 1}, {0, 3}}, {0, 0, 0, 0}); }));  // gap in sequence 0
    CHECK(log.last_pos(1) == 0);                                          // nothing half-applied
    CHECK(throws([&] { log.append({{0, 1}}, {0, 0}); }));                 // repeat
    CHECK(throws([&] { log.read(0, 1, 2); }));
    log.trim(0, 0);
    log.trim(1, 50);
    CHECK(log.last_pos(0) == 0 && log.last_pos(1) == 0);
    log.append({{0, 1}}, {7, 8});
    CHECK((log.read(0, 1, 1) == std::vector<float>{7, 8}));
    log.clear(0);
    CHECK(log.last_pos(0) == -1);

    // Memory must stay close to the rows held: laptops have little to spare.
    ActivationLog big(16);
    for (int pos = 0; pos < 2000; ++pos) big.append({{0, pos}}, std::vector<float>(16, float(pos)));
    CHECK(big.bytes() <= (2000 + 128) * 16 * sizeof(float) && big.read(0, 1999, 1)[0] == 1999);
}

int main() {
    CHECK(crc32("123456789", 9) == 0xCBF43926u);
    random_split_points();
    every_bit_flip_is_caught();
    random_garbage_never_crashes();
    hostile_header_is_refused_before_buffering();
    bad_stream_stays_bad();
    top_k();
    epochs();
    activation_log();
    std::puts("protocol: ok");
}
