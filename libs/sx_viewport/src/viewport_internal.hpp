#pragma once

#include "sx/viewport/renderer_3d.hpp"

#include <cstdint>
#include <vector>

namespace sx::viewport::detail {

struct Vertex3D {
    float px, py, pz;
    float nx, ny, nz;
    float r, g, b;
    float u, v, mat_id; // mat_id: 0=terrain, 1=road, 2=sidewalk, 3=masonry_facade, 4=glass_tower, 5=roof, 6=water, 7=foliage, 8=sdf/ruins
};

struct alignas(16) InstanceData {
    float px, py, pz, scale;
    float r, g, b, yaw;
};

bool cyveyl_compiled_in();
void shutdown_cyveyl_runtime();

Render3DStats render_scene_cyveyl_rgba8(const std::vector<Vertex3D>& verts,
                                        const std::vector<uint32_t>& inds,
                                        const std::vector<Vertex3D>& inst_verts,
                                        const std::vector<uint32_t>& inst_inds,
                                        const std::vector<InstanceData>& gpu_instances,
                                        const Bounds3f& bounds,
                                        const Camera3D& cam,
                                        const Render3DOptions& opts,
                                        std::vector<uint8_t>& out_rgba8);

} // namespace sx::viewport::detail
