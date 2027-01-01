// JSON bodies of the control messages, and the shard manifest.
// Every parse function throws std::runtime_error on bad input.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace prism {

// Written by tools/split_gguf.py next to the chunk files.
struct Manifest {
    struct Chunk {
        std::string path;
        uint64_t    bytes;
        std::string sha256;
        uint64_t    memory_bytes;        // weights it uses while running
        uint64_t    kv_bytes_per_token;  // for all its layers
    };
    std::string        source;  // file name of the model that was split
    uint32_t           n_embd = 0;
    std::vector<Chunk> chunks;

    std::vector<std::string> hashes() const;
};
Manifest load_manifest(const std::string & shard_dir);

struct Hello {
    std::string              node;
    std::string              address;  // HOST:PORT where other nodes reach this one
    std::string              build;    // must be the same text on every node
    uint64_t                 ram_bytes    = 0;
    uint64_t                 memory_bytes = 0;  // how much of it PRISM may fill
    uint64_t                 epoch     = 0;  // newest plan this process has seen
    std::vector<std::string> chunks;         // SHA-256 of each chunk file, from the manifest
};

struct Heartbeat {
    std::string node;
    uint64_t    rss_bytes = 0;  // memory of the worker process, 0 if unknown
    uint32_t    queue     = 0;  // messages it has not started on
};

struct Assignment {
    std::string node;
    std::string address;
    bool        rebuild = true;  // start with an empty KV cache and log; a replay will fill them
};

struct Plan {
    uint32_t                n_seq         = 8;
    uint32_t                n_ctx_per_seq = 2048;
    uint32_t                n_batch       = 128;
    uint32_t                top_k         = 64;
    std::vector<Assignment> chunks;  // chunks[i] says who runs chunk i
};

// State after the acknowledged message was handled.
struct Ack {
    struct Chunk {
        uint16_t             chunk;
        std::vector<int32_t> last_pos;  // indexed by sequence, -1 if empty
        std::vector<int32_t> log_pos;   // the same for its activation log; empty if it keeps none
    };
    std::vector<Chunk> chunks;
};

// Asks the node that runs `chunk` to send part of that chunk's log to the next one.
struct ReplayRequest {
    struct Rows {
        int32_t seq, first, count;
    };
    uint16_t          chunk = 0;
    std::vector<Rows> rows;
};

std::string to_json(const Hello & v);
std::string to_json(const Heartbeat & v);
std::string to_json(const Plan & v);
std::string to_json(const Ack & v);
std::string to_json(const ReplayRequest & v);
std::string seq_end_json(int32_t seq);
std::string trim_json(const std::vector<int32_t> & last_pos);  // one entry per sequence

Hello   parse_hello(const std::string & text);
Heartbeat parse_heartbeat(const std::string & text);
Plan    parse_plan(const std::string & text);
Ack     parse_ack(const std::string & text);
int32_t parse_seq_end(const std::string & text);
ReplayRequest        parse_replay(const std::string & text);
std::vector<int32_t> parse_trim(const std::string & text);

}  // namespace prism
