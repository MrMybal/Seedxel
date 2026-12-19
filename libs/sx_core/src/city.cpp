#include "sx/core/city.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sx {

Vec3f BuildingSpec::local_to_world(const Vec3f& local) const {
    const float c = std::cos(yaw_rad);
    const float s = std::sin(yaw_rad);
    return {
        center.x + local.x * c - local.z * s,
        center.y + local.y,
        center.z + local.x * s + local.z * c,
    };
}

void BuildingSpec::local_footprint_bounds(float& min_x, float& max_x, float& min_z, float& max_z) const {
    min_x = -width_m * 0.5f;
    max_x = width_m * 0.5f;
    min_z = -depth_m * 0.5f;
    max_z = depth_m * 0.5f;
    if (shape == BuildingFootprintShape::Polygonal && footprint_polygon.size() >= 3) {
        // Inverse of local_to_world
        const float c = std::cos(yaw_rad);
        const float s = std::sin(yaw_rad);
        min_x = min_z = std::numeric_limits<float>::max();
        max_x = max_z = std::numeric_limits<float>::lowest();
        for (const auto& p : footprint_polygon) {
            const float dx = p.x - center.x;
            const float dz = p.z - center.z;
            const float lx = dx * c + dz * s;
            const float lz = -dx * s + dz * c;
            min_x = std::min(min_x, lx);
            max_x = std::max(max_x, lx);
            min_z = std::min(min_z, lz);
            max_z = std::max(max_z, lz);
        }
    } else if (shape == BuildingFootprintShape::LShape) {
        // Wing box of city.to_mesh: center (0.35 w, -0.22 d), size (0.52 w, 0.65 d)
        max_x = std::max(max_x, width_m * 0.61f);
        min_z = std::min(min_z, -depth_m * 0.545f);
    } else if (shape == BuildingFootprintShape::UShapeCourtyard) {
        // Wing boxes of city.to_mesh: center (+-0.34 w, -0.42 d), size (0.32 w, 0.45 d)
        min_z = std::min(min_z, -depth_m * 0.645f);
    }
}

std::size_t CityLayout::total_rooms() const {
    std::size_t sum = 0;
    for (const auto& b : buildings) {
        for (const auto& fp : b.floorplans) {
            sum += fp.rooms.size();
        }
    }
    return sum;
}

std::size_t CityLayout::total_furniture() const {
    std::size_t sum = 0;
    for (const auto& b : buildings) {
        for (const auto& fp : b.floorplans) {
            for (const auto& r : fp.rooms) {
                sum += r.furniture.size();
            }
        }
    }
    return sum;
}

std::size_t CityLayout::total_modular_placements() const {
    std::size_t sum = 0;
    for (const auto& b : buildings) {
        sum += b.placements.size();
    }
    return sum;
}

std::size_t MicroDetailSet::count_by_kind(MicroDetailKind k) const {
    std::size_t c = 0;
    for (auto item : kinds) {
        if (item == k) ++c;
    }
    return c;
}

std::size_t DestructionScene::broken_constraint_count() const {
    std::size_t c = 0;
    for (const auto& bc : constraints) {
        if (bc.broken) ++c;
    }
    return c;
}

} // namespace sx
