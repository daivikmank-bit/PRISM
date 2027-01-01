#include "common/control.h"

#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace prism {

using nlohmann::json;

namespace {

// Turns every JSON error (syntax, missing key, wrong type) into one message.
template <typename F>
auto parse(const char * what, const std::string & text, F && read) {
    try {
        return read(json::parse(text));
    } catch (const json::exception & e) {
        throw std::runtime_error(std::string("bad ") + what + ": " + e.what());
    }
}

// nlohmann converts -1 or 2^40 to uint32_t without complaint, so check first.
uint32_t limited(const json & j, const char * key, uint32_t highest) {
    const json & v = j.at(key);
    if (!v.is_number_unsigned() || v.get<uint64_t>() == 0 || v.get<uint64_t>() > highest) {
        throw std::runtime_error(std::string("bad PLAN: ") + key + " is out of range");
    }
    return v.get<uint32_t>();
}

}  // namespace

std::vector<std::string> Manifest::hashes() const {
    std::vector<std::string> out;
    for (const auto & c : chunks) out.push_back(c.sha256);
    return out;
}

Manifest load_manifest(const std::string & shard_dir) {
    const std::string path = shard_dir + "/manifest.json";
    std::ifstream     in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    return parse("manifest", text, [&](const json & j) {
        Manifest m;
        j.at("source").get_to(m.source);
        if (!j.contains("n_embd")) throw std::runtime_error("the manifest is from an older version: run tools/split_gguf.py again");
        j.at("n_embd").get_to(m.n_embd);
        for (const auto & c : j.at("chunks")) {
            if (c.at("index").get<size_t>() != m.chunks.size()) throw std::runtime_error("bad manifest: chunks are out of order");
            m.chunks.push_back({shard_dir + "/" + c.at("file").get<std::string>(), c.at("bytes").get<uint64_t>(),
                                c.at("sha256").get<std::string>(), c.at("memory_bytes").get<uint64_t>(),
                                c.at("kv_bytes_per_token").get<uint64_t>()});
        }
        if (m.chunks.empty()) throw std::runtime_error("bad manifest: no chunks");
        return m;
    });
}

std::string to_json(const Hello & v) {
    return json{{"node", v.node}, {"address", v.address}, {"build", v.build}, {"ram_bytes", v.ram_bytes}, {"memory_bytes", v.memory_bytes},
                {"epoch", v.epoch}, {"chunks", v.chunks}}.dump();
}

Hello parse_hello(const std::string & text) {
    return parse("HELLO", text, [](const json & j) {
        Hello v;
        j.at("node").get_to(v.node);
        j.at("address").get_to(v.address);
        j.at("build").get_to(v.build);
        j.at("ram_bytes").get_to(v.ram_bytes);
        j.at("memory_bytes").get_to(v.memory_bytes);
        j.at("epoch").get_to(v.epoch);
        j.at("chunks").get_to(v.chunks);
        if (v.node.empty()) throw std::runtime_error("bad HELLO: empty node id");
        return v;
    });
}

std::string to_json(const Heartbeat & v) { return json{{"node", v.node}, {"rss_bytes", v.rss_bytes}, {"queue", v.queue}}.dump(); }

Heartbeat parse_heartbeat(const std::string & text) {
    return parse("HEARTBEAT", text, [](const json & j) {
        return Heartbeat{j.at("node").get<std::string>(), j.at("rss_bytes").get<uint64_t>(), j.at("queue").get<uint32_t>()};
    });
}

std::string to_json(const Plan & v) {
    json chunks = json::array();
    for (const auto & c : v.chunks) chunks.push_back({{"node", c.node}, {"address", c.address}, {"rebuild", c.rebuild}});
    return json{{"n_seq", v.n_seq}, {"n_ctx_per_seq", v.n_ctx_per_seq}, {"n_batch", v.n_batch},
                {"top_k", v.top_k}, {"chunks", chunks}}.dump();
}

Plan parse_plan(const std::string & text) {
    return parse("PLAN", text, [](const json & j) {
        Plan v;
        v.n_seq         = limited(j, "n_seq", 256);
        v.n_ctx_per_seq = limited(j, "n_ctx_per_seq", 1u << 20);
        v.n_batch       = limited(j, "n_batch", 1u << 16);
        v.top_k         = limited(j, "top_k", 1u << 20);
        for (const auto & c : j.at("chunks")) {
            v.chunks.push_back({c.at("node").get<std::string>(), c.at("address").get<std::string>(), c.at("rebuild").get<bool>()});
        }
        if (v.chunks.empty()) throw std::runtime_error("bad PLAN: no chunks");
        return v;
    });
}

std::string to_json(const Ack & v) {
    json chunks = json::array();
    for (const auto & c : v.chunks) chunks.push_back({{"chunk", c.chunk}, {"last_pos", c.last_pos}, {"log_pos", c.log_pos}});
    return json{{"chunks", chunks}}.dump();
}

Ack parse_ack(const std::string & text) {
    return parse("ACK", text, [](const json & j) {
        Ack v;
        for (const auto & c : j.at("chunks")) {
            v.chunks.push_back({c.at("chunk").get<uint16_t>(), c.at("last_pos").get<std::vector<int32_t>>(),
                                c.at("log_pos").get<std::vector<int32_t>>()});
        }
        return v;
    });
}

std::string seq_end_json(int32_t seq) { return json{{"seq", seq}}.dump(); }

std::string to_json(const ReplayRequest & v) {
    json rows = json::array();
    for (const auto & r : v.rows) rows.push_back({{"seq", r.seq}, {"first", r.first}, {"count", r.count}});
    return json{{"chunk", v.chunk}, {"rows", rows}}.dump();
}

ReplayRequest parse_replay(const std::string & text) {
    return parse("REPLAY", text, [](const json & j) {
        ReplayRequest v;
        j.at("chunk").get_to(v.chunk);
        for (const auto & r : j.at("rows")) {
            v.rows.push_back({r.at("seq").get<int32_t>(), r.at("first").get<int32_t>(), r.at("count").get<int32_t>()});
        }
        return v;
    });
}

std::string trim_json(const std::vector<int32_t> & last_pos) { return json{{"last_pos", last_pos}}.dump(); }

std::vector<int32_t> parse_trim(const std::string & text) {
    return parse("TRIM", text, [](const json & j) { return j.at("last_pos").get<std::vector<int32_t>>(); });
}

int32_t parse_seq_end(const std::string & text) {
    return parse("SEQ_END", text, [](const json & j) { return j.at("seq").get<int32_t>(); });
}

}  // namespace prism
