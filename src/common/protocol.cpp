#include "common/protocol.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace prism {

namespace {

std::array<uint32_t, 256> make_crc_table() {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        }
        table[i] = c;
    }
    return table;
}

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T> & v) {
    std::vector<uint8_t> out(v.size() * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

template <typename T>
std::vector<T> from_bytes(const std::vector<uint8_t> & bytes) {
    if (bytes.size() % sizeof(T) != 0) throw std::runtime_error("payload size is not a multiple of the element size");
    std::vector<T> out(bytes.size() / sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

uint32_t checksum(Header hdr, const uint8_t * payload, size_t len) {
    hdr.crc32 = 0;
    return crc32(payload, len, crc32(&hdr, sizeof(hdr)));
}

// Every row-carrying message must describe its own payload exactly.
bool shape_ok(const Header & h) {
    switch (static_cast<MsgType>(h.type)) {
        case MsgType::TOKENS:
            return uint64_t(h.n_tokens) * sizeof(TokenRef) == h.meta_len
                && uint64_t(h.n_tokens) * sizeof(int32_t) == h.data_len;
        case MsgType::ACT:
        case MsgType::LOGITS: {
            if (h.dtype > static_cast<uint16_t>(DType::F16)) return false;
            const bool     top   = h.flags & kFlagTopK;
            if (top && (h.type != static_cast<uint8_t>(MsgType::LOGITS) || h.dtype != static_cast<uint16_t>(DType::F32))) return false;
            const uint64_t width = top ? sizeof(TokenLogit) : h.dtype == static_cast<uint16_t>(DType::F16) ? 2 : 4;
            // n_tokens is bounded by meta_len (checked first), so this cannot overflow.
            return uint64_t(h.n_tokens) * sizeof(TokenRef) == h.meta_len
                && uint64_t(h.n_tokens) * h.n_embd * width == h.data_len;
        }
        default:
            return true;
    }
}

}  // namespace

uint32_t crc32(const void * data, size_t len, uint32_t crc) {
    static const auto table = make_crc_table();
    const auto * p = static_cast<const uint8_t *>(data);
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

std::vector<TokenRef> Message::refs() const { return from_bytes<TokenRef>(meta); }
std::vector<int32_t>  Message::tokens() const { return from_bytes<int32_t>(data); }
std::vector<float>    Message::floats() const {
    if (hdr.dtype != static_cast<uint16_t>(DType::F32) || (hdr.flags & kFlagTopK)) throw std::runtime_error("only f32 rows are supported");
    return from_bytes<float>(data);
}
TopRows Message::top() const {
    if (type() != MsgType::LOGITS || !(hdr.flags & kFlagTopK)) throw std::runtime_error("message does not hold top-k logits");
    return TopRows{refs(), hdr.n_embd, from_bytes<TokenLogit>(data)};
}

TopRows top_rows(const std::vector<TokenRef> & refs, uint32_t width, const std::vector<float> & rows, uint32_t k) {
    if (refs.size() * width != rows.size()) throw std::invalid_argument("top_rows: wrong number of values");
    TopRows out;
    out.refs = refs;
    out.k    = std::min(k, width);
    std::vector<TokenLogit> row(width);
    for (size_t i = 0; i < refs.size(); ++i) {
        for (uint32_t t = 0; t < width; ++t) {
            row[t] = {static_cast<int32_t>(t), rows[i * width + t]};
            if (std::isnan(row[t].logit)) throw std::runtime_error("a logit is NaN");
        }
        std::partial_sort(row.begin(), row.begin() + out.k, row.end(), [](const TokenLogit & a, const TokenLogit & b) {
            return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
        });
        out.entries.insert(out.entries.end(), row.begin(), row.begin() + out.k);
    }
    return out;
}

Message make_control(MsgType type, uint64_t epoch, const std::string & body) {
    Message m;
    m.hdr.type  = static_cast<uint8_t>(type);
    m.hdr.epoch = epoch;
    m.data.assign(body.begin(), body.end());
    return m;
}

Message make_tokens(uint16_t dst_chunk, uint64_t epoch, uint64_t batch_id,
                    const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens) {
    if (refs.size() != tokens.size()) throw std::invalid_argument("make_tokens: refs and tokens differ in length");
    Message m;
    m.hdr.type      = static_cast<uint8_t>(MsgType::TOKENS);
    m.hdr.dst_chunk = dst_chunk;
    m.hdr.epoch     = epoch;
    m.hdr.batch_id  = batch_id;
    m.hdr.n_tokens  = static_cast<uint32_t>(refs.size());
    m.meta          = to_bytes(refs);
    m.data          = to_bytes(tokens);
    return m;
}

Message make_rows(MsgType type, uint16_t dst_chunk, uint64_t epoch, uint64_t batch_id,
                  const std::vector<TokenRef> & refs, uint32_t width, const std::vector<float> & rows) {
    if (refs.size() * width != rows.size()) throw std::invalid_argument("make_rows: wrong number of values");
    Message m;
    m.hdr.type      = static_cast<uint8_t>(type);
    m.hdr.dst_chunk = dst_chunk;
    m.hdr.epoch     = epoch;
    m.hdr.batch_id  = batch_id;
    m.hdr.n_tokens  = static_cast<uint32_t>(refs.size());
    m.hdr.n_embd    = width;
    m.meta          = to_bytes(refs);
    m.data          = to_bytes(rows);
    return m;
}

Message make_top(uint16_t dst_chunk, uint64_t epoch, uint64_t batch_id, const TopRows & top) {
    if (top.refs.size() * top.k != top.entries.size()) throw std::invalid_argument("make_top: wrong number of entries");
    Message m;
    m.hdr.type      = static_cast<uint8_t>(MsgType::LOGITS);
    m.hdr.dst_chunk = dst_chunk;
    m.hdr.epoch     = epoch;
    m.hdr.batch_id  = batch_id;
    m.hdr.n_tokens  = static_cast<uint32_t>(top.refs.size());
    m.hdr.n_embd    = top.k;
    m.hdr.flags     = kFlagTopK;
    m.meta          = to_bytes(top.refs);
    m.data          = to_bytes(top.entries);
    return m;
}

std::vector<uint8_t> encode(const Message & msg) {
    if (msg.meta.size() > kMaxMetaBytes || msg.data.size() > kMaxDataBytes) {
        throw std::length_error("message exceeds the protocol size limit");
    }
    Header hdr   = msg.hdr;
    hdr.meta_len = static_cast<uint32_t>(msg.meta.size());
    hdr.data_len = static_cast<uint32_t>(msg.data.size());

    std::vector<uint8_t> out(sizeof(Header));
    out.reserve(sizeof(Header) + msg.meta.size() + msg.data.size());
    out.insert(out.end(), msg.meta.begin(), msg.meta.end());
    out.insert(out.end(), msg.data.begin(), msg.data.end());
    hdr.crc32 = checksum(hdr, out.data() + sizeof(Header), out.size() - sizeof(Header));
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    return out;
}

void FrameDecoder::feed(const uint8_t * bytes, size_t len) {
    if (!error_.empty()) return;
    // Drop consumed bytes before growing, so the buffer stays about one message long.
    if (off_ > 0) {
        buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(off_));
        off_ = 0;
    }
    buf_.insert(buf_.end(), bytes, bytes + len);
}

FrameDecoder::Status FrameDecoder::fail(const std::string & why) {
    error_ = why;
    buf_.clear();
    off_ = 0;
    return Status::BAD;
}

FrameDecoder::Status FrameDecoder::next(Message & out) {
    if (!error_.empty()) return Status::BAD;
    if (buf_.size() - off_ < sizeof(Header)) return Status::NEED_MORE;

    Header hdr;
    std::memcpy(&hdr, buf_.data() + off_, sizeof(hdr));
    // Check everything that decides how much to buffer before trusting the lengths.
    if (hdr.magic != kMagic)                          return fail("bad magic");
    if (hdr.version != kVersion)                      return fail("unsupported protocol version");
    if (hdr.type == 0 || hdr.type > kMaxMsgType)      return fail("unknown message type");
    if (hdr.meta_len > kMaxMetaBytes || hdr.data_len > kMaxDataBytes) return fail("message too large");
    if (!shape_ok(hdr))                               return fail("payload size does not match the header");

    const size_t payload = size_t(hdr.meta_len) + hdr.data_len;
    if (buf_.size() - off_ < sizeof(Header) + payload) return Status::NEED_MORE;

    const uint8_t * body = buf_.data() + off_ + sizeof(Header);
    if (checksum(hdr, body, payload) != hdr.crc32) return fail("checksum mismatch");

    out.hdr = hdr;
    out.meta.assign(body, body + hdr.meta_len);
    out.data.assign(body + hdr.meta_len, body + payload);
    off_ += sizeof(Header) + payload;
    return Status::READY;
}

bool EpochGate::advance(uint64_t epoch) {
    if (epoch <= current_) return false;
    current_ = epoch;
    return true;
}

EpochGate::Verdict EpochGate::check(uint64_t epoch) const {
    if (epoch < current_) return Verdict::STALE;
    return epoch == current_ ? Verdict::ACCEPT : Verdict::FUTURE;
}

}  // namespace prism
