// Command lines of the form --name value.
#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace prism {

class Args {
public:
    Args(int argc, char ** argv, const std::set<std::string> & allowed) {
        for (int i = 1; i < argc; i += 2) {
            const std::string name = argv[i];
            if (name.rfind("--", 0) != 0 || allowed.count(name.substr(2)) == 0) throw std::invalid_argument("unknown option " + name);
            if (i + 1 >= argc) throw std::invalid_argument(name + " needs a value");
            values_[name.substr(2)] = argv[i + 1];
        }
    }
    std::string text(const std::string & name) const {
        const auto it = values_.find(name);
        if (it == values_.end()) throw std::invalid_argument("--" + name + " is required");
        return it->second;
    }
    std::string text(const std::string & name, const std::string & fallback) const {
        return values_.count(name) ? values_.at(name) : fallback;
    }
    uint32_t number(const std::string & name, uint32_t fallback, uint32_t lowest = 1) const {
        return values_.count(name) ? parse(values_.at(name), "--" + name, lowest, 1u << 30) : fallback;
    }
    std::pair<std::string, uint16_t> address(const std::string & name) const { return parse_address(text(name)); }

    static std::pair<std::string, uint16_t> parse_address(const std::string & s) {
        const size_t colon = s.rfind(':');
        if (colon == std::string::npos || colon == 0) throw std::invalid_argument("expected HOST:PORT, got '" + s + "'");
        return {s.substr(0, colon), static_cast<uint16_t>(parse(s.substr(colon + 1), "port", 0, 65535))};
    }

private:
    static uint32_t parse(const std::string & s, const std::string & what, uint32_t lowest, uint32_t highest) {
        const bool digits = !s.empty() && s.size() <= 10 && s.find_first_not_of("0123456789") == std::string::npos;
        const unsigned long long v = digits ? std::stoull(s) : 0;
        if (!digits || v < lowest || v > highest) {
            throw std::invalid_argument(what + " must be a number from " + std::to_string(lowest) + " to " + std::to_string(highest));
        }
        return static_cast<uint32_t>(v);
    }

    std::map<std::string, std::string> values_;
};

}  // namespace prism
