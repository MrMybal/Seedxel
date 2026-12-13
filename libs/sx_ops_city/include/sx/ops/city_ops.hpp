#pragma once

#include "sx/graph/graph.hpp"

namespace sx::ops {

// Registers all Phase 3 city, interior, navigation, and micro-detail operators:
//   - city.generate_buildings
//   - city.to_mesh
//   - nav.build_city_graph
//   - details.micro_scatter_cm
void register_city_operators(graph::OperatorRegistry& registry);

} // namespace sx::ops
