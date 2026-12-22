#pragma once

#include "sx/core/geometry.hpp"

#include <cstdint>
#include <vector>

namespace sx::ops {

// Area-weighted vertex normals; isolated vertices point up.
void recompute_smooth_normals(const std::vector<Vec3f>& pos, const std::vector<uint32_t>& idx, std::vector<Vec3f>& out_nrm);

// Appends to empty buffers the smoothed surface field == iso of an nx x ny x nz grid of samples (x varies first).
// Triangles face the side where the field is lower than iso.
void extract_surface_nets_mesh(const std::vector<float>& field,
                               uint32_t nx, uint32_t ny, uint32_t nz,
                               float iso,
                               const Vec3f& origin,
                               float cell_size,
                               std::vector<Vec3f>& out_pos,
                               std::vector<Vec3f>& out_nrm,
                               std::vector<Vec2f>& out_uv,
                               std::vector<uint32_t>& out_idx);

} // namespace sx::ops
