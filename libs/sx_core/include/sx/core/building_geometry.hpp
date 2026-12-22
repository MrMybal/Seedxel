#pragma once

#include "sx/core/city.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sx {

// ---------------------------------------------------------------------------------------------------------------
// Planar helpers. Polygons are lists of Vec3f in XZ (y ignored) and counter-clockwise, i.e. with a positive
// signed_area_xz; the outward normal of the edge a -> b is then (b.z - a.z, -(b.x - a.x)).
// ---------------------------------------------------------------------------------------------------------------
float signed_area_xz(const std::vector<Vec3f>& poly);
bool point_in_poly_xz(float px, float pz, const std::vector<Vec3f>& poly);
bool is_convex_xz(const std::vector<Vec3f>& poly);
// Part of `subject` inside the convex polygon `clip_ccw`.
std::vector<Vec3f> clip_poly_to_convex_xz(const std::vector<Vec3f>& subject, const std::vector<Vec3f>& clip_ccw);
// Convex pieces covering a simple polygon (the polygon itself when it is convex, triangles otherwise).
std::vector<std::vector<Vec3f>> convex_parts_xz(const std::vector<Vec3f>& poly);
// Moves every edge inwards by its own distance (outwards when negative). Empty when an edge would vanish or flip.
std::vector<Vec3f> offset_polygon_xz(const std::vector<Vec3f>& poly, const std::vector<float>& inset);
std::vector<Vec3f> offset_polygon_xz(const std::vector<Vec3f>& poly, float inset);

// ---------------------------------------------------------------------------------------------------------------
// Building shell shared by the generator, the mesh builder and the structural elements.
// ---------------------------------------------------------------------------------------------------------------
constexpr float kFacadeThicknessM = 0.30f;
constexpr float kSlabThicknessM = 0.25f;
constexpr float kPartitionThicknessM = 0.12f;
constexpr float kCoreWallThicknessM = 0.20f;
constexpr float kDoorHeightM = 2.1f;

// BuildingSpec::tiers, or an equivalent single tier for a building that has none.
std::vector<BuildingTier> building_tiers(const BuildingSpec& b);

// Hole of a facade module: `jamb_m` of wall on each side, `sill_m` below, `lintel_m` above. No hole when open_w is 0.
struct FacadeOpening {
    float jamb_m = 0.0f;
    float sill_m = 0.0f;
    float lintel_m = 0.0f;
    float open_w = 0.0f;
    float open_h = 0.0f;
    bool glazed = false;
};
FacadeOpening facade_opening(const std::string& piece_id, float width_m, float height_m, const std::string& facade_material);

// Number of steps of a stair flight that climbs `rise_m`.
uint32_t stair_steps_for_rise(float rise_m);

// Height of the space under the roof above local point (x, z), measured from the top slab. 0 for a flat roof.
float roof_headroom_at(const BuildingSpec& b, float x, float z);

// Colour of the facade (of the glass for a curtain wall), the same in the viewport, the meshes and the ruins.
Vec3f building_wall_color(const BuildingSpec& b);

struct BuildingSolidOptions {
    bool interiors = true;
    bool furniture = true;
    bool pierce_openings = true;
    bool glazing = true;
};

// Calls `visit` for every solid of the building, in a fixed order. The colour is a linear albedo.
void visit_building_solids(const BuildingSpec& b,
                           const BuildingSolidOptions& options,
                           const std::function<void(const StructuralElement&, const Vec3f& color)>& visit);

// ---------------------------------------------------------------------------------------------------------------
// Geometry of one StructuralElement.
// ---------------------------------------------------------------------------------------------------------------
struct SolidMesh {
    std::vector<Vec3f> positions;
    std::vector<Vec3f> normals;
    std::vector<Vec2f> uvs; // Metres
    std::vector<Vec3f> colors;
    std::vector<uint32_t> indices;
};

// Corners in world space.
std::vector<Vec3f> structural_element_vertices(const StructuralElement& e);
float structural_element_volume(const StructuralElement& e);
// Flat shaded closed surface, wound counter-clockwise seen from outside.
void append_structural_element(SolidMesh& mesh, const StructuralElement& e, const Vec3f& color);

} // namespace sx
