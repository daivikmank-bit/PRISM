#include "common/log.h"

#include <chrono>
#include <cstdio>
#include <ctime>

namespace prism {

static std::string g_name = "prism";

void set_log_name(const std::string & name) { g_name = name; }

void log_line(const std::string & text) {
    using namespace std::chrono;
    const auto        now = system_clock::now();
    const std::time_t t   = system_clock::to_time_t(now);
    std::tm           tm{};
    localtime_r(&t, &tm);
    char when[16];
    std::strftime(when, sizeof(when), "%H:%M:%S", &tm);
    const int ms = int(duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000);
    // One call per line, so lines from different threads do not mix.
    std::fprintf(stderr, "%s.%03d [%s] %s\n", when, ms, g_name.c_str(), text.c_str());
}

}  // namespace prism
