#pragma once

#include "sx/graph/graph.hpp"

namespace sx::ops {

// Registers Phase 6 3D Volumetric SDF operators (overhanging cliffs, caves, arches, CSG booleans, manifold meshing):
//   - sdf.create_cliff_arch
//   - sdf.carve_cave
//   - sdf.to_mesh
void register_sdf_operators(graph::OperatorRegistry& registry);

} // namespace sx::ops
