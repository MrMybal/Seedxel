#pragma once

#include "sx/core/file.hpp"

#include "sx/core/types.hpp"

#include <cstdint>
#include <vector>

namespace sx::io::detail {

// Writes the geometry properties of a USD Mesh prim. Attributes whose length differs from the vertex count are
// left out.
void write_usd_mesh_body(TextWriter& out,
                         const char* indent,
                         const std::vector<Vec3f>& positions,
                         const std::vector<uint32_t>& indices,
                         const std::vector<Vec3f>* normals,
                         const std::vector<Vec2f>* uvs,
                         const std::vector<Vec3f>* colors);

} // namespace sx::io::detail
