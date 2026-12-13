#pragma once

#include "sx/graph/graph.hpp"

namespace sx::ops {

// Registers Phase 12 skeletal & neural simulation operators powered by read-only
// CyKine, CyNSD, CyNCH, CyNFS, and CyNSB adapters.
void register_sim_operators(graph::OperatorRegistry& registry);

} // namespace sx::ops
