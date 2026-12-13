#pragma once

#include "sx/graph/graph.hpp"

namespace sx::ops {

// Registers Houdini-style generalist procedural SOPs:
// mesh.primitive, mesh.transform, mesh.merge, mesh.extrude, mesh.uv_box, mesh.decimate_lod,
// curve.resample, curve.catenary, curve.sweep, geo.copy_to_points, geo.for_each_building.
void register_geo_operators(graph::OperatorRegistry& registry);

} // namespace sx::ops
