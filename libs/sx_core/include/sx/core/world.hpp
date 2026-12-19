#pragma once

#include "sx/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sx {

enum class RoadClass : uint8_t {
    Highway = 0,
    Avenue = 1,
    Street = 2,
    Alley = 3,
    River = 4,
    Path = 5,
    Rail = 6,
};

struct CurveNode {
    uint32_t id = 0;
    Vec3f position{0.0f, 0.0f, 0.0f};
    std::vector<uint32_t> incident_edges;
    bool is_roundabout = false;
    float roundabout_radius_m = 0.0f;

    bool is_intersection() const { return incident_edges.size() >= 3; }
    uint32_t degree() const { return static_cast<uint32_t>(incident_edges.size()); }
};

struct CurveEdge {
    uint32_t id = 0;
    uint32_t start_node = 0;
    uint32_t end_node = 0;
    RoadClass road_class = RoadClass::Street;
    float width = 8.0f;           // Paved carriageway width in meters
    float sidewalk_width = 2.0f;  // Width of each sidewalk in meters
    uint32_t lanes = 2;
    float speed_limit_kmh = 50.0f;
    bool is_bridge = false;
    bool is_tunnel = false;
    bool is_elevated = false;
    bool is_waterfront_quay = false;
    float deck_clearance_m = 0.0f;
    std::vector<Vec3f> samples;   // Polyline points from start_node to end_node

    float total_width() const { return width + 2.0f * sidewalk_width; }
    float compute_length() const;
};

struct CurveNetwork {
    std::vector<CurveNode> nodes;
    std::vector<CurveEdge> edges;

    bool empty() const { return edges.empty(); }
    std::size_t intersection_count() const;
    double total_length() const;
    Bounds3f compute_bounds() const;
};

struct InstancePrototype {
    uint32_t id = 0;
    std::string name;
    std::string category;   // e.g. "canopy_tree", "understory_shrub", "grass_tuft", "rock"
    std::string asset_path; // Optional GLB or Unreal StaticMesh asset path
    float footprint_radius = 1.5f;
    float min_scale = 0.8f;
    float max_scale = 1.25f;
    uint32_t stratum = 0;   // 0=canopy, 1=shrub, 2=ground/rock, 3=modular building kit piece
};

// SoA lightweight instancing container for millions of foliage, rock, or architectural instances.
struct InstanceSet {
    std::vector<InstancePrototype> prototypes;
    std::vector<Vec3f> positions;
    std::vector<Vec3f> normals;
    std::vector<float> yaw_radians;
    std::vector<float> scales;
    std::vector<uint32_t> prototype_ids;
    std::vector<float> health; // 0..1 ecological health/age for per-instance shading variation

    std::size_t count() const { return positions.size(); }
    bool empty() const { return positions.empty(); }
    std::size_t count_by_stratum(uint32_t stratum) const;
    Bounds3f compute_bounds() const;
};

} // namespace sx
