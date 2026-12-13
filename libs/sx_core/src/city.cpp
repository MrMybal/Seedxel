#include "sx/core/city.hpp"

#include <cmath>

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
