#pragma once

#include "sx/graph/graph.hpp"

namespace sx::ops {

// Registers Phase 3 physics & destruction operators:
//   - physics.fracture_and_destroy (Cyphys adapter seam)
void register_physics_operators(graph::OperatorRegistry& registry);

} // namespace sx::ops
