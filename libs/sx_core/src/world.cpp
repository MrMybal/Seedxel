#include "sx/core/world.hpp"

#include <cmath>

namespace sx {

float CurveEdge::compute_length() const {
    if (samples.size() < 2) return 0.0f;
    float len = 0.0f;
    for (std::size_t i = 1; i < samples.size(); ++i) {
        const Vec3f d = samples[i] - samples[i - 1];
        len += std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    }
    return len;
}

std::size_t CurveNetwork::intersection_count() const {
    std::size_t c = 0;
    for (const auto& n : nodes) {
        if (n.is_intersection()) ++c;
    }
    return c;
}

double CurveNetwork::total_length() const {
    double sum = 0.0;
    for (const auto& e : edges) {
        sum += static_cast<double>(e.compute_length());
    }
    return sum;
}

Bounds3f CurveNetwork::compute_bounds() const {
    Bounds3f b;
    for (const auto& e : edges) {
        for (const auto& p : e.samples) {
            b.expand(p);
        }
    }
    return b;
}

std::size_t InstanceSet::count_by_stratum(uint32_t stratum) const {
    std::size_t c = 0;
    for (uint32_t pid : prototype_ids) {
        if (pid < prototypes.size() && prototypes[pid].stratum == stratum) {
            ++c;
        }
    }
    return c;
}

Bounds3f InstanceSet::compute_bounds() const {
    Bounds3f b;
    for (const auto& p : positions) {
        b.expand(p);
    }
    return b;
}

} // namespace sx
