// Timestamped lines on stderr; stdout is kept for results.
#pragma once

#include <string>

namespace prism {

void set_log_name(const std::string & name);  // call before starting threads
void log_line(const std::string & text);

}  // namespace prism
