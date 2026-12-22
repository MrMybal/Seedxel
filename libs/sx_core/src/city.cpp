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
    std::vector<Vec3f> local;
    if (!tiers.empty() && tiers.front().outline.size() >= 3) {
        local = tiers.front().outline;
    } else if (shape == BuildingFootprintShape::Polygonal && footprint_polygon.size() >= 3) {
        // Inverse of local_to_world
        const float c = std::cos(yaw_rad);
        const float s = std::sin(yaw_rad);
        for (const auto& p : footprint_polygon) {
            const float dx = p.x - center.x;
            const float dz = p.z - center.z;
            local.push_back({dx * c + dz * s, 0.0f, -dx * s + dz * c});
        }
    }
    if (local.empty()) return;
    min_x = min_z = std::numeric_limits<float>::max();
    max_x = max_z = std::numeric_limits<float>::lowest();
    for (const auto& p : local) {
        min_x = std::min(min_x, p.x);
        max_x = std::max(max_x, p.x);
        min_z = std::min(min_z, p.z);
        max_z = std::max(max_z, p.z);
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
