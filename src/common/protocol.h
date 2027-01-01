// PRISM wire protocol (plan section 7).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace prism {

constexpr uint32_t kMagic         = 0x4D535250;  // the bytes "PRSM", little-endian
constexpr uint8_t  kVersion       = 1;
constexpr uint32_t kMaxMetaBytes  = 1u << 20;
constexpr uint32_t kMaxDataBytes  = 256u << 20;
constexpr uint16_t kCoordinator   = 0xFFFF;      // dst_chunk for messages not aimed at a chunk

enum class MsgType : uint8_t {
    HELLO = 1, HEARTBEAT, PLAN, TOKENS, ACT, LOGITS, TRIM, REPLAY, SEQ_END, ACK, RESUME, ERROR,
};
constexpr uint8_t kMaxMsgType = static_cast<uint8_t>(MsgType::ERROR);

enum class DType : uint16_t { F32 = 0, F16 = 1 };

enum Flags : uint16_t {
    kFlagReplay = 1 << 0,  // rebuilds a KV cache; never forwarded past the rebuilt chunks
    kFlagPeer   = 1 << 1,  // ERROR only: another node could not be reached, this one is fine
    kFlagTopK   = 1 << 2,  // LOGITS holds n_embd TokenLogit entries per row instead of a full row of floats
};

struct Header {
    uint32_t magic     = kMagic;
    uint8_t  version   = kVersion;
    uint8_t  type      = 0;
    uint16_t dst_chunk = kCoordinator;
    uint64_t epoch     = 0;
    uint64_t batch_id  = 0;
    uint32_t n_tokens  = 0;
    uint32_t n_embd    = 0;  // values per row: hidden size, or for LOGITS the vocab size or top-k
    uint16_t dtype     = 0;
    uint16_t flags     = 0;
    uint32_t meta_len  = 0;
    uint32_t data_len  = 0;
    uint32_t crc32     = 0;  // header (with this field zero) + meta + data
};
static_assert(sizeof(Header) == 48, "the wire header must be 48 bytes with no padding");
#if defined(__BYTE_ORDER__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "PRISM nodes must be little-endian");
#endif

// Which sequence and position one row (token, activation or logits) belongs to.
struct TokenRef {
    int32_t seq;
    int32_t pos;
};
inline bool operator==(const TokenRef & a, const TokenRef & b) { return a.seq == b.seq && a.pos == b.pos; }
static_assert(sizeof(TokenRef) == 8, "TokenRef is sent as raw bytes");

struct TokenLogit {
    int32_t token;
    float   logit;
};
inline bool operator==(const TokenLogit & a, const TokenLogit & b) { return a.token == b.token && a.logit == b.logit; }
static_assert(sizeof(TokenLogit) == 8, "TokenLogit is sent as raw bytes");

// The k best tokens for each row, best first. Equal logits are ordered by token
// ID, so greedy picks the same token as a search through the full row.
struct TopRows {
    std::vector<TokenRef>   refs;
    uint32_t                k = 0;
    std::vector<TokenLogit> entries;  // refs.size() * k
};
// Throws if a logit is NaN, which means the computation has already gone wrong.
TopRows top_rows(const std::vector<TokenRef> & refs, uint32_t width, const std::vector<float> & rows, uint32_t k);

struct Message {
    Header               hdr;
    std::vector<uint8_t> meta;
    std::vector<uint8_t> data;

    MsgType               type() const { return static_cast<MsgType>(hdr.type); }
    std::vector<TokenRef> refs() const;
    std::vector<float>    floats() const;
    std::vector<int32_t>  tokens() const;
    TopRows               top() const;
    std::string           text() const { return std::string(data.begin(), data.end()); }
};

Message make_control(MsgType type, uint64_t epoch, const std::string & body = "");
Message make_tokens(uint16_t dst_chunk, uint64_t epoch, uint64_t batch_id,
                    const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens);
// ACT or LOGITS: one row of `width` floats per ref.
Message make_rows(MsgType type, uint16_t dst_chunk, uint64_t epoch, uint64_t batch_id,
                  const std::vector<TokenRef> & refs, uint32_t width, const std::vector<float> & rows);

Message make_top(uint16_t dst_chunk, uint64_t epoch, uint64_t batch_id, const TopRows & top);

uint32_t             crc32(const void * data, size_t len, uint32_t crc = 0);
std::vector<uint8_t> encode(const Message & msg);  // fills in the lengths and the checksum

// Rebuilds messages from a TCP byte stream, whatever sizes the reads come in.
class FrameDecoder {
public:
    enum class Status { NEED_MORE, READY, BAD };

    void   feed(const uint8_t * bytes, size_t len);
    // BAD is permanent: a corrupt stream cannot be resynchronised, so close the connection.
    Status next(Message & out);
    const std::string & error() const { return error_; }

private:
    Status fail(const std::string & why);

    std::vector<uint8_t> buf_;
    size_t               off_ = 0;
    std::string          error_;
};

// Rejects messages from any plan except the current one (plan section 5, step 2).
class EpochGate {
public:
    enum class Verdict { ACCEPT, STALE, FUTURE };

    explicit EpochGate(uint64_t current = 0) : current_(current) {}
    bool     advance(uint64_t epoch);  // false unless epoch is newer
    Verdict  check(uint64_t epoch) const;
    uint64_t current() const { return current_; }

private:
    uint64_t current_;
};

}  // namespace prism
