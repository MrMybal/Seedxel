#pragma once

#include "sx/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sx {

struct PolyMesh;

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

enum class JunctionControl : uint8_t {
    None = 0,
    Yield = 1,
    Stop = 2,
    TrafficLight = 3,
};

// One road entering a junction. The junction surface replaces the first trim_m metres of the edge.
struct JunctionApproach {
    uint32_t edge_id = 0;
    bool at_start = true;             // The junction node is the edge's start node
    float trim_m = 0.0f;              // Arc length (XZ) from the node to the mouth of the approach
    Vec3f mouth{0.0f, 0.0f, 0.0f};    // Middle of the mouth
    Vec3f direction{1.0f, 0.0f, 0.0f}; // Horizontal unit vector leaving the junction
    JunctionControl control = JunctionControl::None;
    bool has_crosswalk = false;
    float crosswalk_m = 0.0f;         // Distance from the mouth to the middle of the crosswalk
    float stop_line_m = 0.0f;         // Distance from the mouth to the stop line; 0 = no line
};

struct RoadJunction {
    uint32_t node_id = 0;
    Vec3f center{0.0f, 0.0f, 0.0f};
    bool is_roundabout = false;
    float roundabout_radius_m = 0.0f; // Outer edge of the circulating carriageway
    std::vector<JunctionApproach> approaches; // Sorted by increasing atan2(direction.z, direction.x)
    std::vector<Vec3f> polygon;       // Outline including the sidewalk corners, same winding as the approaches
};

struct CurveNetwork {
    std::vector<CurveNode> nodes;
    std::vector<CurveEdge> edges;
    // Filled by roads.generate_intersections; operators that change the topology clear it.
    std::vector<RoadJunction> junctions;

    bool empty() const { return edges.empty(); }
    std::size_t intersection_count() const;
    double total_length() const;
    Bounds3f compute_bounds() const;
};

struct InstancePrototype {
    uint32_t id = 0;
    std::string name;
    std::string category;   // e.g. "canopy_tree", "understory_shrub", "grass_tuft", "rock", "dead_tree", "stump",
                            // "fallen_log", "traffic_light", "road_sign"
    std::string asset_path; // Optional GLB or Unreal StaticMesh asset path
    float footprint_radius = 1.5f;
    float min_scale = 0.8f;
    float max_scale = 1.25f;
    uint32_t stratum = 0;   // 0=canopy, 1=shrub, 2=ground/rock, 3=modular building kit piece, 4=street furniture
    // Optional real geometry of the prototype (metres, base at the origin, +Y up, scale 1). Renderers and exporters
    // instance it when present and fall back to their built-in shape for `category` otherwise.
    std::shared_ptr<const PolyMesh> mesh;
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

    // Optional columns: empty, or one value per instance.
    std::vector<Vec3f> scales3;    // Non-uniform scale, multiplied with `scales` (local X, Y, Z before yaw)
    std::vector<Vec3f> tilts_rad;  // Lean applied before the yaw: x = about local X, z = about local Z (fallen trees)
    std::vector<float> ages_years;

    Vec3f scale3_at(std::size_t i) const {
        const float s = i < scales.size() ? scales[i] : 1.0f;
        return i < scales3.size() ? scales3[i] * s : Vec3f{s, s, s};
    }
    Vec3f tilt_at(std::size_t i) const { return i < tilts_rad.size() ? tilts_rad[i] : Vec3f{}; }

    std::size_t count() const { return positions.size(); }
    bool empty() const { return positions.empty(); }
    std::size_t count_by_stratum(uint32_t stratum) const;
    Bounds3f compute_bounds() const;
};

} // namespace sx
