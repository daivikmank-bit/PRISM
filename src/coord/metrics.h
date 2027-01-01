// What the dashboard shows, as JSON.
#pragma once

#include "coord/cluster.h"
#include "coord/recovery.h"
#include "coord/scheduler.h"

#include <string>

namespace prism {

std::string metrics_json(const std::string & model, const Scheduler & scheduler, const Cluster & cluster, const Recovery & recovery);

}  // namespace prism
