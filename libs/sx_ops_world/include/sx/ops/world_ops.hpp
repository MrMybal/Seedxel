#pragma once

#include "sx/graph/graph.hpp"

namespace sx::ops {

// Registers all Phase 2 macro-world operators:
//   - roads.generate_network
//   - roads.grade_terrain
//   - roads.to_mesh
//   - foliage.ecosystem
void register_world_operators(graph::OperatorRegistry& registry);

} // namespace sx::ops
