#pragma once

#include "sx/core/city.hpp"
#include "sx/core/geometry.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// Internal to sx_ops_physics: convex solids, material fracture and the assemblies of bonded pieces that the
// destruction simulator breaks.
namespace sx::ops::detail {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMaxInteriorNoiseM = 2.0f;   // Upper bound of the interior_noise_m parameter
constexpr float kMinPieceVolumeM3 = 0.002f;  // Cells below this volume are dropped

inline float dot3(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const Vec3f& a) { return std::sqrt(dot3(a, a)); }

// R = Rz(r.z) * Ry(r.y) * Rx(r.x): X is applied first, then Y, then Z. The USD (rotateXYZ) and VAT
// (euler_xyz_to_quat) exporters use the same convention.
inline Vec3f rotate_euler_xyz(const Vec3f& v, const Vec3f& r) {
    const float cx = std::cos(r.x), sx = std::sin(r.x);
    const float cy = std::cos(r.y), sy = std::sin(r.y);
    const float cz = std::cos(r.z), sz = std::sin(r.z);
    const float y1 = v.y * cx - v.z * sx;
    const float z1 = v.y * sx + v.z * cx;
    const float x1 = v.x;
    const float x2 = x1 * cy + z1 * sy;
    const float z2 = -x1 * sy + z1 * cy;
    const float y2 = y1;
    return {x2 * cz - y2 * sz, x2 * sz + y2 * cz, z2};
}

// Yaw about +Y with the convention of BuildingSpec::local_to_world (c = cos(yaw), s = sin(yaw)).
inline Vec3f rotate_yaw(const Vec3f& v, float c, float s) {
    return {v.x * c - v.z * s, v.y, v.x * s + v.z * c};
}

inline float axis_get(const Vec3f& v, int a) { return a == 0 ? v.x : (a == 1 ? v.y : v.z); }
inline void axis_set(Vec3f& v, int a, float val) {
    if (a == 0) v.x = val;
    else if (a == 1) v.y = val;
    else v.z = val;
}

// std::clamp is undefined when lo > hi (a slab thinner than twice the margin): fall back to the middle.
inline float clamp_safe(float v, float lo, float hi) {
    if (lo > hi) return 0.5f * (lo + hi);
    return v < lo ? lo : (v > hi ? hi : v);
}


struct PolyFace3D {
    std::vector<Vec3f> verts; // CCW when viewed from outside (+normal)
    Vec3f normal{0.0f, 1.0f, 0.0f};
    bool is_interior = false; // false = original exterior surface, true = newly cut Voronoi fracture plane
};

struct ConvexPoly3D {
    std::vector<PolyFace3D> faces;
    bool empty() const { return faces.size() < 4; }
};


struct MaterialPalette {
    Vec3f exterior_col;
    Vec3f interior_col;
    float density_kg_m3;
    float glue_mult;
    float default_noise_m;
    std::string pattern_name;
};


// What one piece mesh contributes to the scene telemetry (kept per piece so a rebuilt mesh replaces its
// own counts instead of adding to them).
struct PieceMeshStats {
    uint32_t interior_tris = 0;
    uint32_t rebar_bars = 0;
};


struct SlabDef {
    Vec3f mn;
    Vec3f mx;
    Vec3f aniso{1.0f, 1.0f, 1.0f}; // Used for wood grain orientation
    int target_sites = 12;
};


// One half of a piece cut by a plane through its centre of mass.
struct HalfPoly {
    ConvexPoly3D poly;            // Relative to `com` once the split succeeded
    Vec3f com{0, 0, 0};           // Centre of mass of the half, relative to the centre of mass of the parent
    Vec3f he{0.06f, 0.06f, 0.06f};
    float vol = 0.0f;
    std::vector<Vec3f> hull;
};


ConvexPoly3D make_box_poly(const Vec3f& mn, const Vec3f& mx);
void clip_polyhedron_halfspace(ConvexPoly3D& poly, const Vec3f& plane_pt, const Vec3f& plane_nrm_in, float eps = 1e-5f);
void translate_polyhedron(ConvexPoly3D& poly, const Vec3f& offset);
void yaw_polyhedron(ConvexPoly3D& poly, float c, float s);
void compute_poly_stats(const ConvexPoly3D& poly, Vec3f& out_com, Vec3f& out_he, float& out_vol,
                        std::vector<Vec3f>& out_hull_local);
bool is_known_material(const std::string& mat);
MaterialPalette get_material_palette(const std::string& mat);
float resolve_interior_noise(double param_value, const MaterialPalette& pal);
PieceMeshStats build_piece_mesh_from_poly(const ConvexPoly3D& poly, const Vec3f& sample_origin, const MaterialPalette& pal,
                                          float interior_noise_m, bool add_rebar, uint32_t seed, FracturePiece& fp);
std::vector<ConvexPoly3D> compute_voronoi_cells_for_slab(const Vec3f& slab_min, const Vec3f& slab_max,
                                                         const std::vector<Vec3f>& raw_sites, const Vec3f& aniso_scale);
std::vector<Vec3f> generate_sites_for_slab(const SlabDef& slab, const std::string& mat, const Vec3f& impact_pt,
                                           uint32_t seed, uint32_t slab_salt);
bool split_poly_through_origin(const ConvexPoly3D& parent, const Vec3f& cut_n, HalfPoly& a, HalfPoly& b);
float lowest_hull_offset(const FracturePiece& fp, const Vec3f& rot);
void append_fracture_piece_world(const FracturePiece& fp, const Vec3f& world_pos, const Vec3f& world_rot,
                                 std::vector<Vec3f>& out_p, std::vector<Vec3f>& out_n, std::vector<Vec2f>& out_uv,
                                 std::vector<Vec3f>& out_col, std::vector<uint32_t>& out_idx);
void append_rubble_shard(std::vector<Vec3f>& pos, std::vector<Vec3f>& nrm, std::vector<Vec2f>& uvs,
                         std::vector<Vec3f>& col, std::vector<uint32_t>& idx, const Vec3f& center, const Vec3f& rot,
                         const Vec3f& he, const Vec3f& rgb);

} // namespace sx::ops::detail
