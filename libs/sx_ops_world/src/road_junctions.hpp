#pragma once

#include "sx/core/geometry.hpp"
#include "sx/core/world.hpp"

#include <memory>
#include <vector>

namespace sx::ops::roads {

// A point on an edge measured by arc length (XZ) from one of its two ends.
struct EdgeFrame {
    Vec3f position{0.0f, 0.0f, 0.0f};
    Vec3f direction{1.0f, 0.0f, 0.0f}; // Horizontal unit vector pointing away from that end
};

float edge_length_xz(const CurveEdge& edge);
EdgeFrame edge_frame(const CurveEdge& edge, bool from_start, float distance_m);

// Horizontal unit vector on the right-hand side of a traveller heading along `direction`.
inline Vec3f right_of(const Vec3f& direction) { return {-direction.z, 0.0f, direction.x}; }

struct JunctionOptions {
    bool traffic_lights = true; // Major crossings get lights; otherwise the minor roads stop or yield
    bool signs = true;
    bool crosswalks = true;
};

// One entry per node where at least three at-grade roads meet (Highway, Avenue, Street, Alley; tunnels, viaducts,
// rails, trails and rivers are ignored). Deterministic, in node order.
std::vector<RoadJunction> compute_junctions(const CurveNetwork& net, const JunctionOptions& options);

struct RoadMeshOptions {
    float deck_offset_m = 0.15f;
    bool intersections = true; // Junction surfaces, raised sidewalks and road markings instead of flat ribbons
    bool drive_on_left = false;
};

struct RoadMeshStats {
    std::size_t edges = 0;
    std::size_t junctions = 0;
    std::size_t crosswalks = 0;
    std::size_t stop_lines = 0;
};

std::shared_ptr<PolyMesh> build_road_mesh(const CurveNetwork& net, const RoadMeshOptions& options, RoadMeshStats& stats);

struct StreetFurnitureStats {
    std::size_t traffic_lights = 0;
    std::size_t stop_signs = 0;
    std::size_t yield_signs = 0;
};

// Appends the traffic lights and signs of every controlled approach to `instances`, with their prototypes.
void append_junction_furniture(const CurveNetwork& net, bool drive_on_left, InstanceSet& instances, StreetFurnitureStats& stats);

} // namespace sx::ops::roads
