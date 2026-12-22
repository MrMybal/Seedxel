#pragma once

#include "fracture_core.hpp"

#include <array>

namespace sx::ops::detail {

struct CutTriangle {
    std::array<Vec3f, 3> p{};
    std::array<Vec3f, 3> color{};
    bool interior = false;
};

// Triangles of `mesh` with positions welded on a fine grid. Empty when the surface is not closed (every directed edge
// must have exactly one opposite), since the inside of an open surface is undefined.
std::vector<CutTriangle> closed_mesh_triangles(const PolyMesh& mesh, const Vec3f& color);

// Keeps the part of a closed surface behind every face of `cell` and closes it with cap triangles marked interior.
// Returns false when a cap could not be triangulated.
bool clip_closed_mesh(std::vector<CutTriangle>& tris, const ConvexPoly3D& cell);

} // namespace sx::ops::detail
