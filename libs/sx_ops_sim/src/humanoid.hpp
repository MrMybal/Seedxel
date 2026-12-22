#pragma once

#include "sx/core/geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sx::ops {

struct HumanoidBone {
    const char* name;
    int parent;     // -1 for the root, always lower than the index of the bone
    Vec3f joint;    // Rest position in metres: standing on y = 0, facing +Z
};

const std::vector<HumanoidBone>& humanoid_bones();

struct HumanoidPlacement {
    Vec3f ground{0.0f, 0.0f, 0.0f};
    float yaw = 0.0f;          // atan2(forward.x, forward.z)
    bool seated = false;
    float walk_phase = 0.0f;   // Radians, one full stride every 2 pi
    float walk_amplitude = 0.0f; // 0 = standing still, 1 = full stride
    uint32_t variant = 0;      // Picks the height and the clothes
};

struct HumanoidMesh {
    std::vector<Vec3f> pos, nrm, col;
    std::vector<Vec2f> uv;
    std::vector<uint32_t> idx;
};

// Appends one person: a closed-limb mesh skinned on the skeleton above, so knees, elbows, hips and shoulders bend
// without opening. The lowest point of the shoes touches `ground`. Returns true when CyNSD did the skinning (dual
// quaternions), false for the built-in linear blend skinning.
bool append_humanoid(HumanoidMesh& out, const HumanoidPlacement& placement);

} // namespace sx::ops
