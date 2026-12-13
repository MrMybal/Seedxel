#pragma once

#include "sx/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sx {

// 3D Signed Distance Field Volume (negative = inside solid rock/terrain, positive = open air/cave).
struct SdfVolume {
    uint32_t dim_x = 0;
    uint32_t dim_y = 0;
    uint32_t dim_z = 0;
    Vec3f origin{0.0f, 0.0f, 0.0f};
    float voxel_size_m = 1.0f;
    std::vector<float> values; // Flat [z * dim_y * dim_x + y * dim_x + x]

    bool empty() const { return dim_x == 0 || dim_y == 0 || dim_z == 0 || values.empty(); }
    std::size_t index(uint32_t x, uint32_t y, uint32_t z) const {
        return (static_cast<std::size_t>(z) * dim_y + y) * dim_x + x;
    }
    Vec3f voxel_to_world(float x, float y, float z) const {
        return {origin.x + x * voxel_size_m, origin.y + y * voxel_size_m, origin.z + z * voxel_size_m};
    }
};

} // namespace sx
