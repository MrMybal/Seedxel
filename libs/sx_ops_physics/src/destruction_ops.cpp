#include "sx/ops/physics_ops.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#ifdef SEEDXEL_HAS_CYPHYS
#include <cyphys/collision/ConvexHullShape.h>
#include <cyphys/collision/HeightFieldShape.h>
#include <cyphys/collision/Primitives.h>
#include <cyphys/world/PhysicsWorld.h>
#endif

namespace sx::ops {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMaxInteriorNoiseM = 2.0f;   // Upper bound of the interior_noise_m parameter
constexpr float kMinPieceVolumeM3 = 0.002f;  // Cells below this volume are dropped

float dot3(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float len3(const Vec3f& a) { return std::sqrt(dot3(a, a)); }

// R = Rz(r.z) * Ry(r.y) * Rx(r.x): X is applied first, then Y, then Z. The USD (rotateXYZ) and VAT
// (euler_xyz_to_quat) exporters use the same convention.
Vec3f rotate_euler_xyz(const Vec3f& v, const Vec3f& r) {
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
Vec3f rotate_yaw(const Vec3f& v, float c, float s) {
    return {v.x * c - v.z * s, v.y, v.x * s + v.z * c};
}

float axis_get(const Vec3f& v, int a) { return a == 0 ? v.x : (a == 1 ? v.y : v.z); }
void axis_set(Vec3f& v, int a, float val) {
    if (a == 0) v.x = val;
    else if (a == 1) v.y = val;
    else v.z = val;
}

// std::clamp is undefined when lo > hi (a slab thinner than twice the margin): fall back to the middle.
float clamp_safe(float v, float lo, float hi) {
    if (lo > hi) return 0.5f * (lo + hi);
    return v < lo ? lo : (v > hi ? hi : v);
}

// ============================================================================
// Coherent 3D Value Noise FBM (used for jagged interior fracture cut relief!)
// ============================================================================
float hash3_f32(int ix, int iy, int iz, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u ^
                 static_cast<uint32_t>(iy) * 668265263u ^
                 static_cast<uint32_t>(iz) * 2147483647u ^
                 (seed * 1597334677u);
    h = (h ^ (h >> 13)) * 1274126177u;
    return static_cast<float>((h ^ (h >> 16)) & 0x00FFFFFFu) / 16777215.0f;
}

float value_noise3(const Vec3f& p, uint32_t seed) {
    const int ix = static_cast<int>(std::floor(p.x));
    const int iy = static_cast<int>(std::floor(p.y));
    const int iz = static_cast<int>(std::floor(p.z));
    auto sm = [](float t) { return t * t * (3.0f - 2.0f * t); };
    const float fx = sm(p.x - static_cast<float>(ix));
    const float fy = sm(p.y - static_cast<float>(iy));
    const float fz = sm(p.z - static_cast<float>(iz));
    auto l = [](float a, float b, float t) { return a + (b - a) * t; };
    const float c000 = hash3_f32(ix, iy, iz, seed);
    const float c100 = hash3_f32(ix + 1, iy, iz, seed);
    const float c010 = hash3_f32(ix, iy + 1, iz, seed);
    const float c110 = hash3_f32(ix + 1, iy + 1, iz, seed);
    const float c001 = hash3_f32(ix, iy, iz + 1, seed);
    const float c101 = hash3_f32(ix + 1, iy, iz + 1, seed);
    const float c011 = hash3_f32(ix, iy + 1, iz + 1, seed);
    const float c111 = hash3_f32(ix + 1, iy + 1, iz + 1, seed);
    const float x00 = l(c000, c100, fx), x10 = l(c010, c110, fx);
    const float x01 = l(c001, c101, fx), x11 = l(c011, c111, fx);
    return l(l(x00, x10, fy), l(x01, x11, fy), fz) * 2.0f - 1.0f;
}

float fbm3(const Vec3f& p, uint32_t seed) {
    return 0.57f * value_noise3(p, seed) +
           0.29f * value_noise3(p * 2.13f, seed + 17u) +
           0.14f * value_noise3(p * 4.41f, seed + 53u);
}

// ============================================================================
// Exact 3D Convex Polyhedron Half-Space Clipper (Sutherland-Hodgman 3D!)
// ============================================================================
struct PolyFace3D {
    std::vector<Vec3f> verts; // CCW when viewed from outside (+normal)
    Vec3f normal{0.0f, 1.0f, 0.0f};
    bool is_interior = false; // false = original exterior surface, true = newly cut Voronoi fracture plane
};

struct ConvexPoly3D {
    std::vector<PolyFace3D> faces;
    bool empty() const { return faces.size() < 4; }
};

ConvexPoly3D make_box_poly(const Vec3f& mn, const Vec3f& mx) {
    ConvexPoly3D p;
    p.faces.reserve(6);
    p.faces.push_back({{{mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z}, {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z}}, {0, 0, 1}, false});
    p.faces.push_back({{{mx.x, mn.y, mn.z}, {mn.x, mn.y, mn.z}, {mn.x, mx.y, mn.z}, {mx.x, mx.y, mn.z}}, {0, 0, -1}, false});
    p.faces.push_back({{{mx.x, mn.y, mx.z}, {mx.x, mn.y, mn.z}, {mx.x, mx.y, mn.z}, {mx.x, mx.y, mx.z}}, {1, 0, 0}, false});
    p.faces.push_back({{{mn.x, mn.y, mn.z}, {mn.x, mn.y, mx.z}, {mn.x, mx.y, mx.z}, {mn.x, mx.y, mn.z}}, {-1, 0, 0}, false});
    p.faces.push_back({{{mn.x, mx.y, mx.z}, {mx.x, mx.y, mx.z}, {mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z}}, {0, 1, 0}, false});
    p.faces.push_back({{{mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z}, {mx.x, mn.y, mx.z}, {mn.x, mn.y, mx.z}}, {0, -1, 0}, false});
    return p;
}

// Clips polyhedron to the half-space dot(x - plane_pt, plane_nrm) <= 0 and closes the cut with an interior cap face.
// `eps` is the on-plane tolerance in the units of the polyhedron (callers scale it with the size of the
// polyhedron, which is expressed in coordinates local to its slab or piece, never in world coordinates).
// A zero-length normal (bisector of two identical sites) and a plane that does not cut leave the polyhedron as is.
void clip_polyhedron_halfspace(ConvexPoly3D& poly, const Vec3f& plane_pt, const Vec3f& plane_nrm_in, float eps = 1e-5f) {
    if (poly.faces.empty()) return;
    if (dot3(plane_nrm_in, plane_nrm_in) <= 1e-16f) return;
    const Vec3f nrm = normalize(plane_nrm_in);
    const float weld = eps * 10.0f;

    std::vector<PolyFace3D> next_faces;
    next_faces.reserve(poly.faces.size() + 1);
    std::vector<Vec3f> cap_pts;
    bool any_out = false;

    for (const auto& f : poly.faces) {
        if (f.verts.size() < 3) continue;
        std::vector<Vec3f> out;
        out.reserve(f.verts.size() + 1);
        const std::size_t nv = f.verts.size();
        for (std::size_t i = 0; i < nv; ++i) {
            const Vec3f& a = f.verts[i];
            const Vec3f& b = f.verts[(i + 1) % nv];
            const float da = dot3(a - plane_pt, nrm);
            const float db = dot3(b - plane_pt, nrm);
            const bool a_in = (da <= eps);
            const bool b_in = (db <= eps);

            if (a_in) {
                out.push_back(a);
                if (std::abs(da) <= eps * 4.0f) cap_pts.push_back(a);
            } else {
                any_out = true;
            }
            if (a_in != b_in) {
                const float denom = da - db;
                if (std::abs(denom) > 1e-12f) {
                    const float t = std::clamp(da / denom, 0.0f, 1.0f);
                    const Vec3f inter = a + (b - a) * t;
                    out.push_back(inter);
                    cap_pts.push_back(inter);
                }
            }
        }
        // Clean tiny duplicate edges
        std::vector<Vec3f> clean;
        clean.reserve(out.size());
        for (const auto& v : out) {
            if (clean.empty() || len3(v - clean.back()) > weld) clean.push_back(v);
        }
        if (clean.size() >= 2 && len3(clean.front() - clean.back()) <= weld) clean.pop_back();
        if (clean.size() >= 3) {
            next_faces.push_back({std::move(clean), f.normal, f.is_interior});
        }
    }

    // Nothing lies beyond the plane: the polyhedron is unchanged (a plane flush with a face must not add a
    // second, coincident cap face).
    if (!any_out) return;

    // Build exact CCW cap face on the cutting plane if the plane actually sliced through the polyhedron
    std::vector<Vec3f> unique_cap;
    for (const auto& p : cap_pts) {
        bool dup = false;
        for (const auto& q : unique_cap) {
            if (len3(p - q) < weld * 2.0f) { dup = true; break; }
        }
        if (!dup) unique_cap.push_back(p);
    }

    if (unique_cap.size() >= 3) {
        Vec3f cen{0, 0, 0};
        for (const auto& p : unique_cap) cen = cen + p;
        cen = cen * (1.0f / static_cast<float>(unique_cap.size()));

        const Vec3f up = (std::abs(nrm.y) < 0.9f) ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0};
        const Vec3f t_axis = normalize(cross3(up, nrm));
        const Vec3f b_axis = normalize(cross3(nrm, t_axis)); // cross(t_axis, b_axis) == +nrm!

        std::sort(unique_cap.begin(), unique_cap.end(), [&](const Vec3f& a, const Vec3f& b) {
            const Vec3f da = a - cen, db = b - cen;
            return std::atan2(dot3(da, b_axis), dot3(da, t_axis)) <
                   std::atan2(dot3(db, b_axis), dot3(db, t_axis));
        });
        next_faces.push_back({std::move(unique_cap), nrm, true});
    }

    poly.faces = std::move(next_faces);
}

void scale_polyhedron(ConvexPoly3D& poly, const Vec3f& s) {
    const Vec3f inv_s{
        std::abs(s.x) > 1e-6f ? 1.0f / s.x : 1.0f,
        std::abs(s.y) > 1e-6f ? 1.0f / s.y : 1.0f,
        std::abs(s.z) > 1e-6f ? 1.0f / s.z : 1.0f,
    };
    for (auto& f : poly.faces) {
        for (auto& v : f.verts) v = {v.x * s.x, v.y * s.y, v.z * s.z};
        f.normal = normalize({f.normal.x * inv_s.x, f.normal.y * inv_s.y, f.normal.z * inv_s.z});
    }
}

void translate_polyhedron(ConvexPoly3D& poly, const Vec3f& offset) {
    for (auto& f : poly.faces) {
        for (auto& v : f.verts) v = v + offset;
    }
}

void yaw_polyhedron(ConvexPoly3D& poly, float c, float s) {
    for (auto& f : poly.faces) {
        for (auto& v : f.verts) v = rotate_yaw(v, c, s);
        f.normal = rotate_yaw(f.normal, c, s);
    }
}

float poly_max_dist_to(const ConvexPoly3D& poly, const Vec3f& pt) {
    float md2 = 0.0f;
    for (const auto& f : poly.faces) {
        for (const auto& v : f.verts) {
            const Vec3f d = v - pt;
            md2 = std::max(md2, dot3(d, d));
        }
    }
    return std::sqrt(md2);
}

void compute_poly_stats(const ConvexPoly3D& poly,
                        Vec3f& out_com,
                        Vec3f& out_he,
                        float& out_vol,
                        std::vector<Vec3f>& out_hull_local) {
    Vec3f mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
    std::vector<Vec3f> unique_v;
    for (const auto& f : poly.faces) {
        for (const auto& v : f.verts) {
            mn.x = std::min(mn.x, v.x); mn.y = std::min(mn.y, v.y); mn.z = std::min(mn.z, v.z);
            mx.x = std::max(mx.x, v.x); mx.y = std::max(mx.y, v.y); mx.z = std::max(mx.z, v.z);
            bool dup = false;
            for (const auto& u : unique_v) {
                if (len3(u - v) < 1e-3f) { dup = true; break; }
            }
            if (!dup) unique_v.push_back(v);
        }
    }
    const Vec3f ref = (mn + mx) * 0.5f;
    double vol6 = 0.0;
    Vec3f weighted_com{0, 0, 0};
    for (const auto& f : poly.faces) {
        if (f.verts.size() < 3) continue;
        const Vec3f a = f.verts[0] - ref;
        for (std::size_t i = 1; i + 1 < f.verts.size(); ++i) {
            const Vec3f b = f.verts[i] - ref;
            const Vec3f c = f.verts[i + 1] - ref;
            const double v6 = static_cast<double>(dot3(a, cross3(b, c)));
            vol6 += v6;
            const Vec3f tet_c = (a + b + c) * 0.25f;
            weighted_com = weighted_com + tet_c * static_cast<float>(v6);
        }
    }
    out_vol = static_cast<float>(std::abs(vol6) / 6.0);
    if (std::abs(vol6) > 1e-6) {
        out_com = ref + weighted_com * static_cast<float>(1.0 / vol6);
    } else {
        out_com = ref;
    }
    out_he = {
        std::max(0.06f, (mx.x - mn.x) * 0.5f),
        std::max(0.06f, (mx.y - mn.y) * 0.5f),
        std::max(0.06f, (mx.z - mn.z) * 0.5f),
    };
    out_hull_local.clear();
    out_hull_local.reserve(unique_v.size());
    for (const auto& v : unique_v) out_hull_local.push_back(v - out_com);
}

// ============================================================================
// Material Color Palette + Interior Noise Triangulator + Bent Steel Rebar!
// ============================================================================
struct MaterialPalette {
    Vec3f exterior_col;
    Vec3f interior_col;
    float density_kg_m3;
    float glue_mult;
    float default_noise_m;
    std::string pattern_name;
};

bool is_known_material(const std::string& mat) {
    return mat == "concrete" || mat == "wood" || mat == "glass" || mat == "brick";
}

MaterialPalette get_material_palette(const std::string& mat) {
    if (mat == "wood") {
        return {{0.56f, 0.37f, 0.20f}, {0.86f, 0.74f, 0.52f}, 650.0f, 0.58f, 0.025f, "wood_splinters"};
    }
    if (mat == "glass") {
        return {{0.46f, 0.74f, 0.90f}, {0.84f, 0.96f, 1.00f}, 2500.0f, 0.20f, 0.004f, "glass_radial"};
    }
    if (mat == "brick") {
        return {{0.68f, 0.30f, 0.22f}, {0.50f, 0.26f, 0.20f}, 1950.0f, 0.74f, 0.040f, "brick_masonry"};
    }
    return {{0.76f, 0.74f, 0.70f}, {0.46f, 0.44f, 0.41f}, 2400.0f, 1.00f, 0.055f, "voronoi_concrete"};
}

// Reads interior_noise_m: negative or non-finite means "material default", otherwise bounded.
float resolve_interior_noise(double param_value, const MaterialPalette& pal) {
    if (!(param_value >= 0.0) || !std::isfinite(param_value)) return pal.default_noise_m;
    return static_cast<float>(std::min(param_value, static_cast<double>(kMaxInteriorNoiseM)));
}

void append_local_box_colored(FracturePiece& fp,
                              const Vec3f& center,
                              const Vec3f& rot,
                              const Vec3f& he,
                              const Vec3f& col,
                              bool is_interior) {
    struct Face { Vec3f n; Vec3f v[4]; };
    const Face faces[6] = {
        {{0, 0, 1},  {{-he.x, -he.y, he.z}, {he.x, -he.y, he.z}, {he.x, he.y, he.z}, {-he.x, he.y, he.z}}},
        {{0, 0, -1}, {{he.x, -he.y, -he.z}, {-he.x, -he.y, -he.z}, {-he.x, he.y, -he.z}, {he.x, he.y, -he.z}}},
        {{1, 0, 0},  {{he.x, -he.y, he.z}, {he.x, -he.y, -he.z}, {he.x, he.y, -he.z}, {he.x, he.y, he.z}}},
        {{-1, 0, 0}, {{-he.x, -he.y, -he.z}, {-he.x, -he.y, he.z}, {-he.x, he.y, he.z}, {-he.x, he.y, -he.z}}},
        {{0, 1, 0},  {{-he.x, he.y, he.z}, {he.x, he.y, he.z}, {he.x, he.y, -he.z}, {-he.x, he.y, -he.z}}},
        {{0, -1, 0}, {{-he.x, -he.y, -he.z}, {he.x, -he.y, -he.z}, {he.x, -he.y, he.z}, {-he.x, -he.y, he.z}}},
    };
    for (const auto& f : faces) {
        const uint32_t base = static_cast<uint32_t>(fp.local_positions.size());
        const Vec3f wn = normalize(rotate_euler_xyz(f.n, rot));
        for (int k = 0; k < 4; ++k) {
            fp.local_positions.push_back(center + rotate_euler_xyz(f.v[k], rot));
            fp.local_normals.push_back(wn);
            fp.local_colors.push_back(col);
        }
        fp.local_uvs.push_back({0, 0}); fp.local_uvs.push_back({1, 0});
        fp.local_uvs.push_back({1, 1}); fp.local_uvs.push_back({0, 1});
        fp.local_indices.push_back(base + 0); fp.local_indices.push_back(base + 1); fp.local_indices.push_back(base + 2);
        fp.local_indices.push_back(base + 0); fp.local_indices.push_back(base + 2); fp.local_indices.push_back(base + 3);
        fp.tri_is_interior.push_back(is_interior ? 1u : 0u);
        fp.tri_is_interior.push_back(is_interior ? 1u : 0u);
    }
}

// What one piece mesh contributes to the scene telemetry (kept per piece so a rebuilt mesh replaces its
// own counts instead of adding to them).
struct PieceMeshStats {
    uint32_t interior_tris = 0;
    uint32_t rebar_bars = 0;
};

// Rebuilds the render mesh of a piece. `poly` is relative to the piece's rest centre of mass, in world
// orientation; `sample_origin` is the position of that centre of mass relative to the fractured structure
// and is only used to sample the relief noise and the UV projection continuously across pieces.
PieceMeshStats build_piece_mesh_from_poly(const ConvexPoly3D& poly,
                                          const Vec3f& sample_origin,
                                          const MaterialPalette& pal,
                                          float interior_noise_m,
                                          bool add_rebar,
                                          uint32_t seed,
                                          FracturePiece& fp) {
    PieceMeshStats stats;
    fp.local_positions.clear();
    fp.local_normals.clear();
    fp.local_uvs.clear();
    fp.local_colors.clear();
    fp.local_indices.clear();
    fp.tri_is_interior.clear();
    fp.has_rebar = false;

    auto emit_tri = [&](const Vec3f& a, const Vec3f& b, const Vec3f& c,
                        const Vec2f& ua, const Vec2f& ub, const Vec2f& uc,
                        const Vec3f& col, bool is_int) {
        const Vec3f fn = normalize(cross3(b - a, c - a));
        const uint32_t base = static_cast<uint32_t>(fp.local_positions.size());
        fp.local_positions.push_back(a); fp.local_positions.push_back(b); fp.local_positions.push_back(c);
        fp.local_normals.push_back(fn); fp.local_normals.push_back(fn); fp.local_normals.push_back(fn);
        fp.local_uvs.push_back(ua); fp.local_uvs.push_back(ub); fp.local_uvs.push_back(uc);
        fp.local_colors.push_back(col); fp.local_colors.push_back(col); fp.local_colors.push_back(col);
        fp.local_indices.push_back(base); fp.local_indices.push_back(base + 1); fp.local_indices.push_back(base + 2);
        fp.tri_is_interior.push_back(is_int ? 1u : 0u);
        if (is_int) ++stats.interior_tris;
    };

    int rebar_placed = 0;
    for (std::size_t fi = 0; fi < poly.faces.size(); ++fi) {
        const auto& f = poly.faces[fi];
        if (f.verts.size() < 3) continue;
        const uint32_t face_key = fp.id * 1024u + static_cast<uint32_t>(fi);

        const Vec3f up = (std::abs(f.normal.y) < 0.9f) ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0};
        const Vec3f t_axis = normalize(cross3(up, f.normal));
        const Vec3f b_axis = normalize(cross3(f.normal, t_axis));

        auto proj_uv = [&](const Vec3f& local_p) -> Vec2f {
            const Vec3f sp = local_p + sample_origin;
            return {dot3(sp, t_axis) * 0.35f, dot3(sp, b_axis) * 0.35f};
        };

        // Subtle per-piece color variation so individual fractured shards read clearly!
        const float tone = 0.92f + 0.16f * hash_unit_f32(seed, face_key, 5u);
        const Vec3f col = (f.is_interior ? pal.interior_col : pal.exterior_col) * tone;

        if (!f.is_interior || interior_noise_m <= 1e-4f) {
            const Vec3f v0 = f.verts[0];
            const Vec2f u0 = proj_uv(f.verts[0]);
            for (std::size_t i = 1; i + 1 < f.verts.size(); ++i) {
                emit_tri(v0, f.verts[i], f.verts[i + 1],
                         u0, proj_uv(f.verts[i]), proj_uv(f.verts[i + 1]), col, f.is_interior);
            }
        } else {
            // Subdivide interior fracture plane into centroid + inner ring and apply 3D FBM displacement!
            // Boundary edges stay flush with exterior walls -> zero gaps, genuine jagged rock/concrete relief!
            Vec3f f_cen{0, 0, 0};
            for (const auto& v : f.verts) f_cen = f_cen + v;
            f_cen = f_cen * (1.0f / static_cast<float>(f.verts.size()));

            const float c_disp = fbm3((f_cen + sample_origin) * 2.8f, seed + 101u) * interior_noise_m;
            const Vec3f cen_l = f_cen + f.normal * c_disp;
            const Vec2f cen_uv = proj_uv(f_cen);

            const std::size_t nv = f.verts.size();
            std::vector<Vec3f> ring_l(nv);
            std::vector<Vec2f> ring_uv(nv);
            for (std::size_t i = 0; i < nv; ++i) {
                const Vec3f mid = f.verts[i] * 0.45f + f_cen * 0.55f;
                const float md = fbm3((mid + sample_origin) * 3.1f, seed + 211u) * interior_noise_m * 0.75f;
                ring_l[i] = mid + f.normal * md;
                ring_uv[i] = proj_uv(mid);
            }
            for (std::size_t i = 0; i < nv; ++i) {
                const std::size_t j = (i + 1) % nv;
                const Vec3f bi = f.verts[i], bj = f.verts[j];
                const Vec2f ubi = proj_uv(f.verts[i]), ubj = proj_uv(f.verts[j]);
                // Inner triangle to centroid
                emit_tri(cen_l, ring_l[i], ring_l[j], cen_uv, ring_uv[i], ring_uv[j], col * 0.94f, true);
                // Outer quad (2 tris) from inner displaced ring to flush boundary edge
                emit_tri(ring_l[i], bi, bj, ring_uv[i], ubi, ubj, col, true);
                emit_tri(ring_l[i], bj, ring_l[j], ring_uv[i], ubj, ring_uv[j], col * 0.97f, true);
            }

            // Optional protruding bent steel rebar rods on reinforced concrete fracture faces!
            if (add_rebar && rebar_placed < 2 && hash_unit_f32(seed, face_key, 19u) < 0.45f) {
                const float rod_len = 0.28f + 0.42f * hash_unit_f32(seed, face_key, 23u);
                const float bend_y = (hash_unit_f32(seed, face_key, 29u) - 0.5f) * 0.65f;
                const float bend_x = (hash_unit_f32(seed, face_key, 31u) - 0.5f) * 0.65f;
                const Vec3f rod_dir = normalize(f.normal + t_axis * bend_x + b_axis * bend_y);
                const Vec3f rod_center = f_cen + rod_dir * (rod_len * 0.45f);
                const float yaw = std::atan2(rod_dir.x, rod_dir.z);
                const float pitch = -std::asin(std::clamp(rod_dir.y, -1.0f, 1.0f));
                append_local_box_colored(fp, rod_center, {pitch, yaw, 0.0f}, {0.018f, 0.018f, rod_len * 0.5f},
                                         {0.25f, 0.17f, 0.13f}, true);
                fp.has_rebar = true;
                ++rebar_placed;
                ++stats.rebar_bars;
            }
        }
    }
    return stats;
}

// ============================================================================
// Exact 3D Voronoi Half-Space Cell Generator with Early-Out & Anisotropy
// ============================================================================
// The clipping runs in coordinates centred on the slab (then scaled by the anisotropy), so its tolerances
// do not depend on where the structure sits in the world. Cells are returned in the frame of the inputs.
std::vector<ConvexPoly3D> compute_voronoi_cells_for_slab(const Vec3f& slab_min,
                                                         const Vec3f& slab_max,
                                                         const std::vector<Vec3f>& raw_sites,
                                                         const Vec3f& aniso_scale) {
    if (raw_sites.empty()) return {};
    const std::size_t ns = raw_sites.size();
    const Vec3f slab_cen = (slab_min + slab_max) * 0.5f;
    std::vector<Vec3f> s_sites(ns);
    for (std::size_t i = 0; i < ns; ++i) {
        const Vec3f r = raw_sites[i] - slab_cen;
        s_sites[i] = {r.x * aniso_scale.x, r.y * aniso_scale.y, r.z * aniso_scale.z};
    }
    const Vec3f half = (slab_max - slab_min) * 0.5f;
    const Vec3f smax{half.x * aniso_scale.x, half.y * aniso_scale.y, half.z * aniso_scale.z};
    const Vec3f smin = smax * -1.0f;
    const Vec3f inv_aniso{1.0f / aniso_scale.x, 1.0f / aniso_scale.y, 1.0f / aniso_scale.z};
    const bool anisotropic = (aniso_scale.x != 1.0f || aniso_scale.y != 1.0f || aniso_scale.z != 1.0f);
    const float eps = std::max(1e-5f, 1.5e-6f * len3(smax - smin));

    std::vector<ConvexPoly3D> cells;
    cells.reserve(ns);
    std::vector<std::pair<float, std::size_t>> order;
    order.reserve(ns);

    for (std::size_t i = 0; i < ns; ++i) {
        ConvexPoly3D poly = make_box_poly(smin, smax);
        order.clear();
        for (std::size_t j = 0; j < ns; ++j) {
            if (i == j) continue;
            const Vec3f d = s_sites[j] - s_sites[i];
            order.push_back({dot3(d, d), j});
        }
        // Ties are broken by site index so the clipping order does not depend on the sort implementation.
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first < b.first : a.second < b.second;
        });

        for (const auto& [d2, j] : order) {
            if (poly.empty()) break;
            if (d2 <= eps * eps) continue; // Coincident sites have no bisector
            const float max_r = poly_max_dist_to(poly, s_sites[i]);
            if (std::sqrt(d2) > 2.02f * max_r) break; // Mathematically exact Voronoi early-out!
            const Vec3f mid = (s_sites[i] + s_sites[j]) * 0.5f;
            const Vec3f nrm = s_sites[j] - s_sites[i];
            clip_polyhedron_halfspace(poly, mid, nrm, eps);
        }
        if (!poly.empty()) {
            if (anisotropic) scale_polyhedron(poly, inv_aniso);
            translate_polyhedron(poly, slab_cen);
            cells.push_back(std::move(poly));
        }
    }
    return cells;
}

// ============================================================================
// Material-Specific 3D Voronoi Seed Generators (Concrete / Wood / Glass / Brick)
// ============================================================================
struct SlabDef {
    Vec3f mn;
    Vec3f mx;
    Vec3f aniso{1.0f, 1.0f, 1.0f}; // Used for wood grain orientation
    int target_sites = 12;
};

// Removes every site closer than min_sep to a site kept before it (stable, order-preserving).
void dedupe_sites(std::vector<Vec3f>& sites, float min_sep) {
    std::vector<Vec3f> kept;
    kept.reserve(sites.size());
    const float m2 = min_sep * min_sep;
    for (const auto& s : sites) {
        bool dup = false;
        for (const auto& k : kept) {
            const Vec3f d = s - k;
            if (dot3(d, d) < m2) { dup = true; break; }
        }
        if (!dup) kept.push_back(s);
    }
    sites = std::move(kept);
}

std::vector<Vec3f> generate_sites_for_slab(const SlabDef& slab,
                                           const std::string& mat,
                                           const Vec3f& impact_pt,
                                           uint32_t seed,
                                           uint32_t slab_salt) {
    const Vec3f sz = slab.mx - slab.mn;
    const Vec3f cen = (slab.mn + slab.mx) * 0.5f;
    const float diag = len3(sz);
    const int n_sites = std::max(3, slab.target_sites);
    std::vector<Vec3f> sites;
    sites.reserve(static_cast<std::size_t>(n_sites) + 1u);

    if (mat == "glass") {
        // Radial spiderweb pattern: concentric rings x radial rays centered on closest point to impact!
        Vec3f local_imp{0, 0, 0};
        for (int a = 0; a < 3; ++a) {
            const float margin = std::min(0.05f, 0.25f * axis_get(sz, a));
            axis_set(local_imp, a, clamp_safe(axis_get(impact_pt, a), axis_get(slab.mn, a) + margin, axis_get(slab.mx, a) - margin));
        }
        // Find the 2 widest slab axes for the glass pane plane
        const int ax_thin = (sz.x <= sz.y && sz.x <= sz.z) ? 0 : ((sz.y <= sz.z) ? 1 : 2);
        const int a1 = (ax_thin + 1) % 3, a2 = (ax_thin + 2) % 3;

        const float span1 = axis_get(sz, a1), span2 = axis_get(sz, a2);
        const float lo1 = axis_get(slab.mn, a1), hi1 = axis_get(slab.mx, a1);
        const float lo2 = axis_get(slab.mn, a2), hi2 = axis_get(slab.mx, a2);
        const float p1 = axis_get(local_imp, a1), p2 = axis_get(local_imp, a2);
        const float max_rad = std::sqrt(span1 * span1 + span2 * span2) * 0.65f;
        const int rings = std::clamp(n_sites / 5, 2, 5);
        const int spokes = std::max(4, n_sites / rings);

        sites.push_back(local_imp);
        for (int r = 1; r <= rings; ++r) {
            const float rf = static_cast<float>(r) / static_cast<float>(rings);
            const float rad = max_rad * (0.14f + 0.86f * rf * rf); // Tighter rings near impact!
            for (int k = 0; k < spokes; ++k) {
                const uint32_t st = slab_salt * 65536u + static_cast<uint32_t>(r * 256 + k);
                const float ang = (static_cast<float>(k) + 0.25f * (hash_unit_f32(seed, st, 1u) - 0.5f) + 0.35f * static_cast<float>(r)) *
                                  (2.0f * kPi / static_cast<float>(spokes));
                const float ca = std::cos(ang), sa = std::sin(ang);
                // Distance along this spoke to the edge of the pane. A spoke longer than that is shortened
                // along its own direction (never clamped per axis, which sent every such spoke to the same
                // corner): outer rings stay ordered and no two sites coincide.
                float reach = std::numeric_limits<float>::max();
                if (ca > 1e-6f) reach = std::min(reach, (hi1 - p1) / ca);
                else if (ca < -1e-6f) reach = std::min(reach, (lo1 - p1) / ca);
                if (sa > 1e-6f) reach = std::min(reach, (hi2 - p2) / sa);
                else if (sa < -1e-6f) reach = std::min(reach, (lo2 - p2) / sa);
                reach = std::max(0.0f, reach);
                const float dist = std::min(rad, reach * (0.55f + 0.40f * rf));
                Vec3f pt = local_imp;
                axis_set(pt, a1, clamp_safe(p1 + ca * dist, lo1, hi1));
                axis_set(pt, a2, clamp_safe(p2 + sa * dist, lo2, hi2));
                axis_set(pt, ax_thin, axis_get(cen, ax_thin));
                sites.push_back(pt);
            }
        }
        dedupe_sites(sites, std::max(1e-4f, 0.004f * max_rad));
        return sites;
    }

    if (mat == "brick") {
        // Running-bond staggered masonry courses (alternating half-brick offset per row!).
        // The bricks lie in the plane of the slab: courses are stacked along Y for a wall, and along the
        // shorter horizontal axis for a horizontal slab (roof, floor), never through the thickness.
        const int rows = std::max(2, static_cast<int>(std::round(std::sqrt(static_cast<float>(n_sites) * 0.9f))));
        const int cols = std::max(2, (n_sites + rows - 1) / rows);
        int ax_thin = (sz.x >= sz.z) ? 2 : 0;
        if (sz.y < sz.x && sz.y < sz.z) ax_thin = 1;
        int ax_row = 1;
        int ax_col = (ax_thin == 2) ? 0 : 2;
        if (ax_thin == 1) {
            ax_col = (sz.x >= sz.z) ? 0 : 2;
            ax_row = (ax_col == 0) ? 2 : 0;
        }
        for (int r = 0; r < rows; ++r) {
            const float ty = (static_cast<float>(r) + 0.5f) / static_cast<float>(rows);
            const float stagger = (r % 2 == 1) ? 0.5f : 0.0f;
            for (int c = 0; c < cols; ++c) {
                const uint32_t st = slab_salt * 65536u + static_cast<uint32_t>(r * 256 + c);
                const float tc = std::clamp((static_cast<float>(c) + 0.5f + stagger * 0.65f + (hash_unit_f32(seed, st, 1u) - 0.5f) * 0.14f) /
                                                static_cast<float>(cols), 0.04f, 0.96f);
                const float jy = (hash_unit_f32(seed, st, 2u) - 0.5f) * 0.05f / static_cast<float>(rows);
                Vec3f pt = cen;
                axis_set(pt, ax_col, axis_get(slab.mn, ax_col) + tc * axis_get(sz, ax_col));
                axis_set(pt, ax_row, axis_get(slab.mn, ax_row) + std::clamp(ty + jy, 0.04f, 0.96f) * axis_get(sz, ax_row));
                sites.push_back(pt);
            }
        }
        dedupe_sites(sites, std::max(1e-4f, 1e-3f * diag));
        return sites;
    }

    // Concrete & Wood: 55% impact-clustered Voronoi sites + 45% stratified structural sites!
    const int n_imp = (mat == "concrete") ? (n_sites * 55) / 100 : (n_sites * 35) / 100;
    const Vec3f clamped_imp{
        clamp_safe(impact_pt.x, slab.mn.x, slab.mx.x),
        clamp_safe(impact_pt.y, slab.mn.y, slab.mx.y),
        clamp_safe(impact_pt.z, slab.mn.z, slab.mx.z),
    };
    for (int i = 0; i < n_sites; ++i) {
        const uint32_t st = slab_salt * 1009u + static_cast<uint32_t>(i) * 17u + 3u;
        const float u1 = hash_unit_f32(seed, st, 1u);
        const float u2 = hash_unit_f32(seed, st, 2u);
        const float u3 = hash_unit_f32(seed, st, 3u);
        Vec3f pt{slab.mn.x + u1 * sz.x, slab.mn.y + u2 * sz.y, slab.mn.z + u3 * sz.z};
        if (i < n_imp) {
            // Pull radially toward impact point with power-law concentration!
            const float pull = 0.25f + 0.65f * std::pow(hash_unit_f32(seed, st, 4u), 1.6f);
            pt = clamped_imp + (pt - clamped_imp) * pull;
        }
        sites.push_back(pt);
    }
    dedupe_sites(sites, std::max(1e-4f, 1e-3f * diag));
    return sites;
}

// ============================================================================
// Build Fractured Pieces + Voronoi Adjacency Graph from Building or PolyMesh!
// ============================================================================
struct FracturedAssembly {
    // Per piece, relative to the rest centre of mass of the piece (FracturePiece::initial_pos), in world
    // orientation: the frame of FracturePiece::local_positions.
    std::vector<ConvexPoly3D> polys;
    std::vector<FracturePiece> pieces;
    std::vector<BreakableConstraint> constraints;
    std::vector<PieceMeshStats> mesh_stats;
    Vec3f base_center{0, 0, 0};   // World position of the ground centre of the fractured volume
    Vec3f center_world{0, 0, 0};  // World centre of the fractured volume
    Vec3f size{12.0f, 12.0f, 10.0f}; // Width (local X), height, depth (local Z)
    float yaw_rad = 0.0f;         // Rotation of the local frame about +Y (BuildingSpec::yaw_rad)
    float ground_y = 0.0f;
    float foundation_depth = 0.0f; // Depth of the walls below ground_y (BuildingSpec::foundation_depth_m)
    Vec3f impact_origin{0, 0, 0}; // World
    uint32_t interior_cut_tris = 0;
    uint32_t rebar_bars = 0;
    std::string pattern_name;
    std::string source;  // "city_building", "input_mesh_bounds" or "standalone_placeholder"
    std::string volume;  // What was actually fractured
    std::string error;   // Non-empty: nothing was built
};

FracturedAssembly build_material_fracture_assembly(const std::vector<GeometryContainer>& inputs,
                                                   int64_t building_index,
                                                   bool use_input_mesh,
                                                   const std::string& mat,
                                                   uint32_t target_pieces,
                                                   float eff_noise,
                                                   bool rebar_enabled,
                                                   float glue_strength_n,
                                                   uint32_t seed) {
    FracturedAssembly out;
    const MaterialPalette pal = get_material_palette(mat);
    out.pattern_name = pal.pattern_name;
    const bool do_rebar = rebar_enabled && (mat == "concrete");

    const GeometryContainer* in = inputs.empty() ? nullptr : &inputs[0];
    const bool has_mesh = in && in->mesh && in->mesh->positions && !in->mesh->positions->empty();
    const bool has_city = in && in->city && !in->city->buildings.empty();

    Vec3f base_center{0.0f, 0.0f, 0.0f};
    float bw = 12.0f, bh = 12.0f, bd = 10.0f;
    float yaw = 0.0f;
    float foundation = 0.0f;
    bool solid_mesh_mode = false;

    auto use_mesh_bounds = [&]() {
        const Bounds3f b = in->mesh->compute_bounds();
        base_center = {(b.min_pt.x + b.max_pt.x) * 0.5f, b.min_pt.y, (b.min_pt.z + b.max_pt.z) * 0.5f};
        bw = std::max(0.5f, b.max_pt.x - b.min_pt.x);
        bh = std::max(0.5f, b.max_pt.y - b.min_pt.y);
        bd = std::max(0.5f, b.max_pt.z - b.min_pt.z);
        solid_mesh_mode = true;
        out.source = "input_mesh_bounds";
        out.volume = "axis_aligned_bounding_box_of_mesh";
    };

    if (use_input_mesh) {
        if (!has_mesh) {
            out.error = "use_input_mesh=1 but input 0 carries no PolyMesh";
            return out;
        }
        use_mesh_bounds();
    } else if (building_index < 0) {
        out.source = "standalone_placeholder";
        out.volume = "placeholder_12x12x10_hollow_shell";
    } else if (has_city) {
        const auto& buildings = in->city->buildings;
        if (static_cast<uint64_t>(building_index) >= buildings.size()) {
            out.error = "building_index " + std::to_string(building_index) + " is out of range (the CityLayout has " +
                        std::to_string(buildings.size()) + " buildings)";
            return out;
        }
        const auto& b = buildings[static_cast<std::size_t>(building_index)];
        base_center = b.center;
        yaw = b.yaw_rad;
        bw = std::max(2.0f, b.width_m);
        bh = std::max(2.5f, static_cast<float>(b.floors) * b.floor_height_m);
        bd = std::max(2.0f, b.depth_m);
        // The walls go down into the ground like the building mesh does; those pieces are static anchors.
        foundation = std::isfinite(b.foundation_depth_m) ? std::clamp(b.foundation_depth_m, 0.0f, 12.0f) : 0.0f;
        out.source = "city_building";
        out.volume = "oriented_bounding_shell_of_building";
    } else if (has_mesh) {
        use_mesh_bounds();
    } else if (!in || in->empty()) {
        // Nothing is connected: the documented standalone demo building.
        out.source = "standalone_placeholder";
        out.volume = "placeholder_12x12x10_hollow_shell";
    } else {
        out.error = "input 0 has neither a CityLayout building nor a PolyMesh to fracture "
                    "(set building_index=-1 for the standalone 12x12x10 placeholder building)";
        return out;
    }
    if (!std::isfinite(base_center.x) || !std::isfinite(base_center.y) || !std::isfinite(base_center.z) ||
        !std::isfinite(bw) || !std::isfinite(bh) || !std::isfinite(bd) || !std::isfinite(yaw)) {
        out.error = "the fracture target has non-finite bounds";
        return out;
    }

    const float yc = std::cos(yaw), ys = std::sin(yaw);
    const bool has_yaw = (yaw != 0.0f);

    // Everything below is built in the local frame of the structure: origin at the ground centre, +X along
    // the width, +Z along the depth. Pieces are rotated by the yaw and moved to the world at the end.
    const Vec3f lmin{-bw * 0.5f, 0.0f, -bd * 0.5f};
    const Vec3f lmax{bw * 0.5f, bh, bd * 0.5f};
    const Vec3f impact_local{bw * 0.28f, bh * 0.58f, bd * 0.44f};

    out.base_center = base_center;
    out.size = {bw, bh, bd};
    out.yaw_rad = yaw;
    out.ground_y = base_center.y;
    out.foundation_depth = foundation;
    out.center_world = {base_center.x, base_center.y + bh * 0.5f, base_center.z};
    out.impact_origin = base_center + rotate_yaw(impact_local, yc, ys);

    // Build structural slabs (hollow architectural walls + roof/floors for buildings, or 1 solid volume for PolyMesh!)
    std::vector<SlabDef> slabs;
    const bool is_wood = (mat == "wood");
    if (solid_mesh_mode) {
        const Vec3f wood_aniso = (bh >= bw && bh >= bd) ? Vec3f{7.5f, 1.0f, 7.5f} : Vec3f{1.0f, 7.5f, 7.5f};
        slabs.push_back({lmin, lmax, is_wood ? wood_aniso : Vec3f{1, 1, 1}, static_cast<int>(target_pieces)});
    } else {
        const float wt = std::clamp(std::min(bw, bd) * 0.08f, 0.35f, 0.75f);
        const float st = std::clamp(bh * 0.05f, 0.30f, 0.55f);
        const int per_wall = std::max(10, static_cast<int>(target_pieces) / 5);
        const int per_slab = std::max(6, static_cast<int>(target_pieces) / 8);
        const float wall_bottom = lmin.y - foundation;

        // Front (+Z) & Back (-Z) walls
        slabs.push_back({{lmin.x, wall_bottom, lmax.z - wt},
                         {lmax.x, lmax.y - st, lmax.z},
                         is_wood ? Vec3f{7.5f, 1.0f, 1.0f} : Vec3f{1, 1, 1}, per_wall});
        slabs.push_back({{lmin.x, wall_bottom, lmin.z},
                         {lmax.x, lmax.y - st, lmin.z + wt},
                         is_wood ? Vec3f{7.5f, 1.0f, 1.0f} : Vec3f{1, 1, 1}, per_wall});
        // Right (+X) & Left (-X) walls
        slabs.push_back({{lmax.x - wt, wall_bottom, lmin.z + wt},
                         {lmax.x, lmax.y - st, lmax.z - wt},
                         is_wood ? Vec3f{1.0f, 1.0f, 7.5f} : Vec3f{1, 1, 1}, per_wall});
        slabs.push_back({{lmin.x, wall_bottom, lmin.z + wt},
                         {lmin.x + wt, lmax.y - st, lmax.z - wt},
                         is_wood ? Vec3f{1.0f, 1.0f, 7.5f} : Vec3f{1, 1, 1}, per_wall});
        // Roof slab
        slabs.push_back({{lmin.x, lmax.y - st, lmin.z},
                         {lmax.x, lmax.y, lmax.z},
                         is_wood ? Vec3f{1.0f, 1.0f, 7.5f} : Vec3f{1, 1, 1}, per_slab});
        // Mid-height interior floor slab (adds authentic exposed interior deck in collapsed ruins!)
        if (bh >= 6.5f) {
            const float fy = lmin.y + bh * 0.48f;
            slabs.push_back({{lmin.x + wt, fy - st * 0.45f, lmin.z + wt},
                             {lmax.x - wt, fy + st * 0.45f, lmax.z - wt},
                             is_wood ? Vec3f{1.0f, 1.0f, 7.5f} : Vec3f{1, 1, 1}, std::max(5, per_slab - 2)});
        }
    }

    // Fracture every slab using exact 3D Voronoi half-space clipping!
    for (std::size_t si = 0; si < slabs.size(); ++si) {
        const auto sites = generate_sites_for_slab(slabs[si], mat, impact_local, seed, static_cast<uint32_t>(si + 1));
        auto cells = compute_voronoi_cells_for_slab(slabs[si].mn, slabs[si].mx, sites, slabs[si].aniso);
        for (auto& poly : cells) {
            // Local frame -> world orientation (still relative to the ground centre of the structure).
            if (has_yaw) yaw_polyhedron(poly, yc, ys);

            Vec3f com{0, 0, 0}, he{0.2f, 0.2f, 0.2f};
            float vol = 0.0f;
            std::vector<Vec3f> hull;
            compute_poly_stats(poly, com, he, vol, hull);
            if (vol < kMinPieceVolumeM3) continue;
            translate_polyhedron(poly, com * -1.0f);

            float lowest = 0.0f;
            for (const auto& h : hull) lowest = std::min(lowest, h.y);

            FracturePiece fp;
            fp.id = static_cast<uint32_t>(out.pieces.size());
            fp.material = mat;
            fp.half_extents = he;
            fp.mass_kg = std::max(15.0f, vol * pal.density_kg_m3);
            fp.initial_pos = base_center + com;
            fp.final_pos = fp.initial_pos;
            fp.is_static_anchor = ((com.y + lowest) <= 0.45f);
            fp.convex_hull_points = std::move(hull);
            fp.cluster_id = static_cast<uint32_t>(si);
            fp.fracture_level = 1;
            fp.dynamic_release_frame = 0;

            const PieceMeshStats stats = build_piece_mesh_from_poly(poly, com, pal, eff_noise, do_rebar, seed, fp);
            if (fp.local_indices.empty()) continue;

            out.interior_cut_tris += stats.interior_tris;
            out.rebar_bars += stats.rebar_bars;
            out.mesh_stats.push_back(stats);
            out.polys.push_back(std::move(poly));
            out.pieces.push_back(std::move(fp));
        }
    }

    // Build the neighbor adjacency constraint graph (pieces whose world AABBs touch within 0.22 m!)
    const std::size_t np = out.pieces.size();
    const float touch_pad = 0.22f;
    for (std::size_t i = 0; i < np; ++i) {
        const auto& a = out.pieces[i];
        for (std::size_t j = i + 1; j < np; ++j) {
            const auto& b = out.pieces[j];
            if (std::abs(a.initial_pos.x - b.initial_pos.x) <= (a.half_extents.x + b.half_extents.x + touch_pad) &&
                std::abs(a.initial_pos.y - b.initial_pos.y) <= (a.half_extents.y + b.half_extents.y + touch_pad) &&
                std::abs(a.initial_pos.z - b.initial_pos.z) <= (a.half_extents.z + b.half_extents.z + touch_pad)) {
                const uint32_t pair_key = static_cast<uint32_t>(i) * 65537u + static_cast<uint32_t>(j);
                const float jitter = 0.78f + 0.44f * hash_unit_f32(seed, pair_key, 9u);
                out.constraints.push_back({static_cast<uint32_t>(i), static_cast<uint32_t>(j),
                                           glue_strength_n * pal.glue_mult * jitter, false});
            }
        }
    }
    return out;
}

// One half of a piece cut by a plane through its centre of mass.
struct HalfPoly {
    ConvexPoly3D poly;            // Relative to `com` once the split succeeded
    Vec3f com{0, 0, 0};           // Centre of mass of the half, relative to the centre of mass of the parent
    Vec3f he{0.06f, 0.06f, 0.06f};
    float vol = 0.0f;
    std::vector<Vec3f> hull;
};

// Splits `parent` (relative to its own centre of mass) by the plane through the origin of normal cut_n.
// `a` is the half behind the plane (dot <= 0), `b` the half in front of it.
bool split_poly_through_origin(const ConvexPoly3D& parent, const Vec3f& cut_n, HalfPoly& a, HalfPoly& b) {
    a.poly = parent;
    b.poly = parent;
    clip_polyhedron_halfspace(a.poly, {0, 0, 0}, cut_n);
    clip_polyhedron_halfspace(b.poly, {0, 0, 0}, cut_n * -1.0f);
    if (a.poly.empty() || b.poly.empty()) return false;
    compute_poly_stats(a.poly, a.com, a.he, a.vol, a.hull);
    compute_poly_stats(b.poly, b.com, b.he, b.vol, b.hull);
    if (a.vol < kMinPieceVolumeM3 || b.vol < kMinPieceVolumeM3) return false;
    translate_polyhedron(a.poly, a.com * -1.0f);
    translate_polyhedron(b.poly, b.com * -1.0f);
    return true;
}

#ifndef SEEDXEL_HAS_CYPHYS
// Lowest point of a piece below its centre of mass for the rotation `rot` (negative or zero).
// Only the built-in fallback solver needs it.
float lowest_hull_offset(const FracturePiece& fp, const Vec3f& rot) {
    if (fp.convex_hull_points.empty()) return -fp.half_extents.y;
    float lowest = std::numeric_limits<float>::max();
    for (const auto& h : fp.convex_hull_points) {
        lowest = std::min(lowest, rotate_euler_xyz(h, rot).y);
    }
    return lowest;
}
#endif

// Appends a transformed FracturePiece into a combined world-space PolyMesh (with vertex colors!)
void append_fracture_piece_world(const FracturePiece& fp,
                                 const Vec3f& world_pos,
                                 const Vec3f& world_rot,
                                 std::vector<Vec3f>& out_p,
                                 std::vector<Vec3f>& out_n,
                                 std::vector<Vec2f>& out_uv,
                                 std::vector<Vec3f>& out_col,
                                 std::vector<uint32_t>& out_idx) {
    const uint32_t base = static_cast<uint32_t>(out_p.size());
    const std::size_t nv = fp.local_positions.size();
    for (std::size_t i = 0; i < nv; ++i) {
        out_p.push_back(world_pos + rotate_euler_xyz(fp.local_positions[i], world_rot));
        out_n.push_back(normalize(rotate_euler_xyz(i < fp.local_normals.size() ? fp.local_normals[i] : Vec3f{0, 1, 0}, world_rot)));
        out_uv.push_back(i < fp.local_uvs.size() ? fp.local_uvs[i] : Vec2f{0, 0});
        out_col.push_back(i < fp.local_colors.size() ? fp.local_colors[i] : Vec3f{0.65f, 0.63f, 0.60f});
    }
    for (uint32_t id : fp.local_indices) out_idx.push_back(base + id);
}

void append_rubble_shard(std::vector<Vec3f>& pos,
                         std::vector<Vec3f>& nrm,
                         std::vector<Vec2f>& uvs,
                         std::vector<Vec3f>& col,
                         std::vector<uint32_t>& idx,
                         const Vec3f& center,
                         const Vec3f& rot,
                         const Vec3f& he,
                         const Vec3f& rgb) {
    // Angular 8-face rubble rock prism (octahedral-ish wedge, not a cube!)
    const Vec3f v[6] = {
        {0, he.y, 0}, {he.x, 0, 0}, {0, 0, he.z},
        {-he.x, 0, 0}, {0, 0, -he.z}, {0, -he.y * 0.7f, 0},
    };
    const int tris[8][3] = {
        {0,2,1}, {0,3,2}, {0,4,3}, {0,1,4},
        {5,1,2}, {5,2,3}, {5,3,4}, {5,4,1},
    };
    for (const auto& t : tris) {
        const Vec3f a = center + rotate_euler_xyz(v[t[0]], rot);
        const Vec3f b = center + rotate_euler_xyz(v[t[1]], rot);
        const Vec3f c = center + rotate_euler_xyz(v[t[2]], rot);
        const Vec3f fn = normalize(cross3(b - a, c - a));
        const uint32_t base = static_cast<uint32_t>(pos.size());
        pos.push_back(a); pos.push_back(b); pos.push_back(c);
        nrm.push_back(fn); nrm.push_back(fn); nrm.push_back(fn);
        uvs.push_back({0, 0}); uvs.push_back({1, 0}); uvs.push_back({0.5f, 1});
        col.push_back(rgb); col.push_back(rgb); col.push_back(rgb);
        idx.push_back(base); idx.push_back(base + 1); idx.push_back(base + 2);
    }
}

void write_fracture_metadata(GeometryContainer& out, const FracturedAssembly& a) {
    out.metadata["fracture_source"] = a.source;
    out.metadata["fracture_volume"] = a.volume;
    out.metadata["fracture_yaw_rad"] = std::to_string(a.yaw_rad);
    out.metadata["fracture_foundation_depth_m"] = std::to_string(a.foundation_depth);
    out.metadata["fracture_size_m"] = std::to_string(a.size.x) + " " + std::to_string(a.size.y) + " " + std::to_string(a.size.z);
}

#ifdef SEEDXEL_HAS_CYPHYS
// ============================================================================
// Seedxel (Y-up, metres) <-> CyPhys / CySkalyr (Z-up, centimetres) adapter
// ============================================================================
// The two frames differ by the swap of Y and Z, which is a reflection M (det = -1). Points and linear
// velocities map through M. Rotations do not: R_sx = M * R_cy * M is the rotation of the same angle about
// the axis -M*a, so a quaternion (v, w) maps to (-M*v, w) and an angular velocity w to -M*w (both ways).
cyskalyr::DVec3 to_cy_pos(const Vec3f& p) {
    return cyskalyr::DVec3{static_cast<double>(p.x) * 100.0, static_cast<double>(p.z) * 100.0, static_cast<double>(p.y) * 100.0};
}
Vec3f from_cy_pos(const cyskalyr::DVec3& p) {
    return {static_cast<float>(p.x * 0.01), static_cast<float>(p.z * 0.01), static_cast<float>(p.y * 0.01)};
}
cyskalyr::Vec3 to_cy_vec(const Vec3f& v) {
    return cyskalyr::Vec3{v.x * 100.0f, v.z * 100.0f, v.y * 100.0f};
}
Vec3f from_cy_vec(const cyskalyr::Vec3& v) {
    return {v.x * 0.01f, v.z * 0.01f, v.y * 0.01f};
}
cyskalyr::Vec3 to_cy_angular(const Vec3f& w) {
    return cyskalyr::Vec3{-w.x, -w.z, -w.y};
}
// CyPhys rotation -> Euler angles of rotate_euler_xyz (R = Rz * Ry * Rx in the Seedxel frame).
Vec3f cy_quat_to_euler_sx(const cyskalyr::Quat& q) {
    const float x = -q.x, y = -q.z, z = -q.y, w = q.w;
    const float rx = std::atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
    const float ry = std::asin(std::clamp(2.0f * (w * y - z * x), -1.0f, 1.0f));
    const float rz = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    return {rx, ry, rz};
}

// Collision proxies are the convex cells themselves, shrunk about their centre of mass so that neighbours,
// which share a face exactly, start separated instead of touching or overlapping (the solver then has
// nothing to push apart at frame 0, and the blast velocities are left alone).
constexpr float kHullShrink = 0.95f;

std::shared_ptr<const cyphys::Shape> make_cy_box_shape(const Vec3f& he) {
    return std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{
        std::max(4.0f, he.x * 100.0f * kHullShrink),
        std::max(4.0f, he.z * 100.0f * kHullShrink),
        std::max(4.0f, he.y * 100.0f * kHullShrink),
    });
}

// `poly` is relative to the centre of mass of the piece (the body origin), in the Seedxel frame.
std::shared_ptr<const cyphys::Shape> make_cy_piece_shape(const ConvexPoly3D& poly, const Vec3f& he) {
    // 1. Weld the per-face vertex lists into one indexed closed surface.
    std::vector<Vec3f> verts;
    std::vector<std::vector<uint32_t>> loops;
    std::vector<Vec3f> loop_normals;
    const float weld2 = 1e-3f * 1e-3f;
    for (const auto& f : poly.faces) {
        if (f.verts.size() < 3) continue;
        std::vector<uint32_t> loop;
        loop.reserve(f.verts.size());
        for (const auto& v : f.verts) {
            uint32_t id = static_cast<uint32_t>(verts.size());
            for (std::size_t k = 0; k < verts.size(); ++k) {
                const Vec3f d = verts[k] - v;
                if (dot3(d, d) < weld2) { id = static_cast<uint32_t>(k); break; }
            }
            if (static_cast<std::size_t>(id) == verts.size()) verts.push_back(v);
            if (loop.empty() || loop.back() != id) loop.push_back(id);
        }
        if (loop.size() >= 2 && loop.front() == loop.back()) loop.pop_back();
        if (loop.size() < 3) continue; // A sliver that welded away: its neighbours still close the surface
        for (std::size_t a = 0; a < loop.size(); ++a) {
            for (std::size_t b = a + 1; b < loop.size(); ++b) {
                // A face that touches itself cannot be described as a hull face: use the box instead.
                if (loop[a] == loop[b]) return make_cy_box_shape(he);
            }
        }
        loops.push_back(std::move(loop));
        loop_normals.push_back(f.normal);
    }
    if (verts.size() < 4 || loops.size() < 4) return make_cy_box_shape(he);

    // 2. To the CyPhys frame (Y/Z swap, cm), shrunk about the centre of mass.
    std::vector<cyskalyr::Vec3> cv;
    cv.reserve(verts.size());
    const float k_cm = 100.0f * kHullShrink;
    for (const auto& v : verts) cv.push_back(cyskalyr::Vec3{v.x * k_cm, v.z * k_cm, v.y * k_cm});

    // 3. Faces (outward normal, vertices ordered so that the Newell normal agrees with it: the swap of Y and
    //    Z mirrors the winding, so the Seedxel order is reversed) and exact mass properties by signed
    //    tetrahedra about the origin, at unit density.
    std::vector<cyphys::ConvexFace> faces;
    std::vector<uint32_t> face_idx;
    double vol6 = 0.0;
    double wsum[3] = {0.0, 0.0, 0.0};
    double cov[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    auto accumulate = [&](const cyskalyr::Vec3& a, const cyskalyr::Vec3& b, const cyskalyr::Vec3& c) {
        const double p0[3] = {static_cast<double>(a.x), static_cast<double>(a.y), static_cast<double>(a.z)};
        const double p1[3] = {static_cast<double>(b.x), static_cast<double>(b.y), static_cast<double>(b.z)};
        const double p2[3] = {static_cast<double>(c.x), static_cast<double>(c.y), static_cast<double>(c.z)};
        const double det = p0[0] * (p1[1] * p2[2] - p1[2] * p2[1]) +
                           p0[1] * (p1[2] * p2[0] - p1[0] * p2[2]) +
                           p0[2] * (p1[0] * p2[1] - p1[1] * p2[0]); // 6 * signed volume
        vol6 += det;
        for (int i = 0; i < 3; ++i) wsum[i] += (p0[i] + p1[i] + p2[i]) * det * 0.25;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                cov[i][j] += det * (2.0 * (p0[i] * p0[j] + p1[i] * p1[j] + p2[i] * p2[j]) +
                                    (p0[i] * p1[j] + p1[i] * p0[j]) +
                                    (p0[i] * p2[j] + p2[i] * p0[j]) +
                                    (p1[i] * p2[j] + p2[i] * p1[j])) / 120.0;
            }
        }
    };
    for (std::size_t li = 0; li < loops.size(); ++li) {
        const Vec3f& ns = loop_normals[li];
        const float nl = len3(ns);
        if (!(nl > 0.5f)) continue;
        const cyskalyr::Vec3 n{ns.x / nl, ns.z / nl, ns.y / nl};
        std::vector<uint32_t> order(loops[li].rbegin(), loops[li].rend());
        auto newell_dot = [&](const std::vector<uint32_t>& o) -> float {
            float acc = 0.0f;
            for (std::size_t a = 0; a < o.size(); ++a) {
                const cyskalyr::Vec3& p = cv[o[a]];
                const cyskalyr::Vec3& q = cv[o[(a + 1) % o.size()]];
                acc += (p.y * q.z - p.z * q.y) * n.x + (p.z * q.x - p.x * q.z) * n.y + (p.x * q.y - p.y * q.x) * n.z;
            }
            return acc;
        };
        if (!(newell_dot(order) > 0.0f)) {
            std::reverse(order.begin(), order.end());
            if (!(newell_dot(order) > 0.0f)) continue; // Degenerate face
        }
        float dist = -std::numeric_limits<float>::max();
        for (uint32_t id : order) dist = std::max(dist, cv[id].x * n.x + cv[id].y * n.y + cv[id].z * n.z);
        cyphys::ConvexFace cf{};
        cf.normal = n;
        cf.distance = dist;
        cf.firstIndex = static_cast<uint32_t>(face_idx.size());
        cf.indexCount = static_cast<uint32_t>(order.size());
        for (uint32_t id : order) face_idx.push_back(id);
        faces.push_back(cf);
        for (std::size_t a = 1; a + 1 < order.size(); ++a) {
            accumulate(cv[order[0]], cv[order[a]], cv[order[a + 1]]);
        }
    }
    const double vol = vol6 / 6.0;
    if (faces.size() < 4 || !(vol > 1.0) || !std::isfinite(vol)) return make_cy_box_shape(he);

    const double com[3] = {wsum[0] / vol6, wsum[1] / vol6, wsum[2] / vol6};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) cov[i][j] -= vol * com[i] * com[j];
    }
    const double floor_i = vol * 1e-6;
    const float ixx = static_cast<float>(std::max(cov[1][1] + cov[2][2], floor_i));
    const float iyy = static_cast<float>(std::max(cov[0][0] + cov[2][2], floor_i));
    const float izz = static_cast<float>(std::max(cov[0][0] + cov[1][1], floor_i));
    const float ixy = static_cast<float>(-cov[0][1]);
    const float iyz = static_cast<float>(-cov[1][2]);
    const float izx = static_cast<float>(-cov[2][0]);
    if (!std::isfinite(ixx) || !std::isfinite(iyy) || !std::isfinite(izz) ||
        !std::isfinite(ixy) || !std::isfinite(iyz) || !std::isfinite(izx)) {
        return make_cy_box_shape(he);
    }
    const cyskalyr::Mat3 inertia{
        cyskalyr::Vec3{ixx, ixy, izx},
        cyskalyr::Vec3{ixy, iyy, iyz},
        cyskalyr::Vec3{izx, iyz, izz},
    };
    return std::make_shared<cyphys::ConvexHullShape>(
        std::move(cv), std::move(faces), std::move(face_idx), static_cast<float>(vol),
        cyskalyr::Vec3{static_cast<float>(com[0]), static_cast<float>(com[1]), static_cast<float>(com[2])},
        cyphys::InertiaTensor{inertia});
}
#endif // SEEDXEL_HAS_CYPHYS

} // namespace

void register_physics_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    // ========================================================================
    // 1. physics.material_fracture (Pure Exact 3D Voronoi & Material Fracture)
    // ========================================================================
    registry.register_op({
        "physics.material_fracture",
        "Physics",
        "Performs exact 3D Voronoi half-space material fracture (concrete+rebar, anisotropic wood splinters, radial spiderweb glass, running-bond brick) with 3D FBM interior cut relief. A CityBuilding is fractured as the hollow shell of its oriented bounding box (yaw honoured; footprint shape and openings are not); a PolyMesh is fractured as its solid axis-aligned bounding box (cells are not clipped against the mesh surface). See the fracture_source / fracture_volume metadata.",
        1,
        1,
        {
            {"seed", "Seed", "Fracture RNG seed", int64_t{7070}},
            {"building_index", "Building Index", "Target CityLayout building (0-based). -1 = standalone 12x12x10 m placeholder building at the origin, whatever the input", int64_t{0}},
            {"use_input_mesh", "Fracture Input PolyMesh", "1 = fracture the bounding box of the input PolyMesh, 0 = CityBuilding (or the PolyMesh when the input has no CityLayout)", int64_t{0}},
            {"material", "Material Pattern", "concrete, wood, glass, or brick", std::string("concrete")},
            {"piece_count", "Target Voronoi Pieces", "Approximate fractured shard count (8..240)", int64_t{72}},
            {"interior_noise_m", "Interior Cut Relief (m)", "3D FBM displacement on interior fracture planes (0..2, -1 = material default)", -1.0},
            {"rebar_enabled", "Exposed Rebar (Concrete)", "1 = generate bent steel rebar on broken concrete cuts", int64_t{1}},
            {"explode_view_m", "Exploded View Offset (m)", "Radial shard separation for visual inspection (0 = assembled)", 0.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 7070));
            const int64_t b_idx = param_i64(node, "building_index", 0);
            const bool use_mesh = (param_i64(node, "use_input_mesh", 0) != 0);
            const std::string mat = param_str(node, "material", "concrete");
            const uint32_t target_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "piece_count", 72), 8, 240));
            const bool rebar = (param_i64(node, "rebar_enabled", 1) != 0);
            const float explode_m = static_cast<float>(std::clamp(param_f64(node, "explode_view_m", 0.0), 0.0, 20.0));

            if (!is_known_material(mat)) {
                res.error = "physics.material_fracture: unknown material '" + mat + "' (expected concrete, wood, glass or brick)";
                return res;
            }
            const float eff_noise = resolve_interior_noise(param_f64(node, "interior_noise_m", -1.0), get_material_palette(mat));

            auto asm_res = build_material_fracture_assembly(inputs, b_idx, use_mesh, mat, target_n,
                                                            eff_noise, rebar, 45000.0f, seed);
            if (!asm_res.error.empty()) {
                res.error = "physics.material_fracture: " + asm_res.error;
                return res;
            }
            if (asm_res.pieces.empty()) {
                res.error = "physics.material_fracture produced zero valid Voronoi cells";
                return res;
            }

            const Vec3f cen = asm_res.center_world;
            auto m_pos = std::make_shared<std::vector<Vec3f>>();
            auto m_nrm = std::make_shared<std::vector<Vec3f>>();
            auto m_uvs = std::make_shared<std::vector<Vec2f>>();
            auto m_col = std::make_shared<std::vector<Vec3f>>();
            auto m_idx = std::make_shared<std::vector<uint32_t>>();

            auto scene = std::make_shared<DestructionScene>();
            scene->sim_frames = 1;
            scene->dt = 1.0f / 60.0f;
            scene->fracture_pattern = asm_res.pattern_name;
            scene->interior_cut_triangles = asm_res.interior_cut_tris;
            scene->rebar_bar_count = asm_res.rebar_bars;
            scene->constraints = std::move(asm_res.constraints);
            scene->frame_transforms.reserve(asm_res.pieces.size());

            for (auto& fp : asm_res.pieces) {
                Vec3f p = fp.initial_pos;
                if (explode_m > 1e-4f) {
                    const Vec3f dir = normalize(fp.initial_pos - cen);
                    p = p + dir * explode_m;
                }
                fp.final_pos = p;
                scene->frame_transforms.push_back({p, {0, 0, 0}});
                append_fracture_piece_world(fp, p, {0, 0, 0}, *m_pos, *m_nrm, *m_uvs, *m_col, *m_idx);
            }
            scene->pieces = std::move(asm_res.pieces);

            auto mesh = std::make_shared<PolyMesh>();
            mesh->positions = m_pos; mesh->normals = m_nrm; mesh->uvs = m_uvs;
            mesh->colors = m_col; mesh->indices = m_idx;
            mesh->material_name = "SeedxelFracture_" + mat;
            mesh->residency = BufferResidency::CpuOnly;
            scene->baked_ruins_mesh = mesh;

            res.output = inputs.empty() ? GeometryContainer{} : inputs[0];
            res.output.destruction = std::move(scene);
            res.output.mesh = std::move(mesh);
            res.output.metadata["fracture_pattern"] = asm_res.pattern_name;
            res.output.metadata["fracture_pieces"] = std::to_string(res.output.destruction->pieces.size());
            res.output.metadata["fracture_interior_tris"] = std::to_string(asm_res.interior_cut_tris);
            res.output.metadata["fracture_rebar_bars"] = std::to_string(asm_res.rebar_bars);
            write_fracture_metadata(res.output, asm_res);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // ========================================================================
    // 2. physics.fracture_and_destroy (3D Voronoi Material Fracture + Dynamic
    //    2-Level Impact Re-Fracture CyPhys 60 Hz RBD Simulation!)
    // ========================================================================
    registry.register_op({
        "physics.fracture_and_destroy",
        "Physics",
        "Fractures a structure via exact 3D Voronoi Material Fracture (concrete+rebar, wood splinters, radial glass, brick) with interior noise relief, runs a 60Hz rigid-body collapse with dynamic mid-sim impact re-fracture, and bakes ruins + frame cache (frame 0 is the rest pose). With CyPhys the pieces collide as convex hulls; without it (metadata used_cyphys=false) a built-in fallback integrates each piece against the ground plane only, with no piece-to-piece collisions. A CityBuilding is fractured as the hollow shell of its oriented bounding box, a PolyMesh as its solid axis-aligned bounding box.",
        1,
        1,
        {
            {"seed", "Seed", "Fracture & debris RNG seed", int64_t{5050}},
            {"building_index", "Target Building Index", "Building index from CityLayout (0-based). -1 = standalone 12x12x10 m placeholder building at the origin, whatever the input", int64_t{0}},
            {"use_input_mesh", "Use Input PolyMesh", "1 = fracture the bounding box of the input PolyMesh", int64_t{0}},
            {"subdiv_x", "Fracture Density X", "Controls target Voronoi piece count", int64_t{5}},
            {"subdiv_y", "Fracture Density Y", "Controls target Voronoi piece count", int64_t{5}},
            {"subdiv_z", "Fracture Density Z", "Controls target Voronoi piece count", int64_t{4}},
            {"blast_force", "Blast Impulse (N*s)", "Explosion / impact impulse magnitude", 180000.0},
            {"blast_radius_m", "Blast Radius (m)", "Damage radius around impact origin. 0 = automatic (85% of the bounding diagonal, at least 9 m); a positive value is used as given", 0.0},
            {"glue_strength_n", "Glue Strength (N)", "Breakable constraint threshold", 45000.0},
            {"sim_frames", "Simulation Frames", "Number of 60Hz frames in the cache (frame 0 = rest pose)", int64_t{90}},
            {"material", "Material Pattern", "concrete, brick, wood, or glass", std::string("concrete")},
            {"interior_noise_m", "Interior Cut Relief (m)", "3D FBM displacement on interior cuts (0..2, -1 = material default)", -1.0},
            {"rebar_enabled", "Exposed Steel Rebar", "1 = bent rebar on broken concrete chunks", int64_t{1}},
            {"enable_impact_refracture", "Dynamic Impact Re-Fracture", "1 = shatter falling chunks dynamically upon hard ground/body impact", int64_t{1}},
            {"impact_refracture_dv", "Re-Fracture Delta-V (m/s)", "Impact velocity shock threshold triggering secondary shattering", 2.8},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 5050));
            const int64_t b_idx = param_i64(node, "building_index", 0);
            const bool use_mesh = (param_i64(node, "use_input_mesh", 0) != 0);
            const uint32_t nx = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "subdiv_x", 5), 2, 16));
            const uint32_t ny = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "subdiv_y", 5), 2, 16));
            const uint32_t nz = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "subdiv_z", 4), 2, 16));
            const float blast_force = static_cast<float>(std::clamp(param_f64(node, "blast_force", 180000.0), 0.0, 1.0e9));
            const double blast_r_param = param_f64(node, "blast_radius_m", 0.0);
            const float glue_str = static_cast<float>(std::clamp(param_f64(node, "glue_strength_n", 45000.0), 100.0, 1.0e9));
            const uint32_t sim_frames = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_frames", 90), 1, 600));
            const std::string mat = param_str(node, "material", "concrete");
            const bool rebar = (param_i64(node, "rebar_enabled", 1) != 0);
            const bool dyn_refracture = (param_i64(node, "enable_impact_refracture", 1) != 0);
            const float refracture_dv = static_cast<float>(std::clamp(param_f64(node, "impact_refracture_dv", 2.8), 0.5, 40.0));

            if (!is_known_material(mat)) {
                res.error = "physics.fracture_and_destroy: unknown material '" + mat + "' (expected concrete, wood, glass or brick)";
                return res;
            }
            const MaterialPalette pal = get_material_palette(mat);
            const float eff_noise = resolve_interior_noise(param_f64(node, "interior_noise_m", -1.0), pal);

            const uint32_t target_pieces = std::clamp<uint32_t>(2u * (nx * ny + nz * ny) + nx * nz, 48u, 180u);
            auto asm_res = build_material_fracture_assembly(inputs, b_idx, use_mesh, mat, target_pieces,
                                                            eff_noise, rebar, glue_str, seed);
            if (!asm_res.error.empty()) {
                res.error = "physics.fracture_and_destroy: " + asm_res.error;
                return res;
            }
            if (asm_res.pieces.empty()) {
                res.error = "physics.fracture_and_destroy produced zero fractured pieces";
                return res;
            }

            const float diag = len3(asm_res.size);
            // An explicit radius is used as given; 0 (the default) keeps the automatic radius.
            const float eff_blast_r = (blast_r_param > 0.0 && std::isfinite(blast_r_param))
                ? static_cast<float>(std::clamp(blast_r_param, 0.5, 5000.0))
                : std::max(9.0f, diag * 0.85f);
            const Vec3f blast_origin = asm_res.impact_origin;
            const Vec3f base_center = asm_res.base_center;
            const float ground_y = asm_res.ground_y;

            auto scene = std::make_shared<DestructionScene>();
            scene->sim_frames = sim_frames;
            scene->dt = 1.0f / 60.0f;
            scene->fracture_pattern = asm_res.pattern_name;
            scene->interior_cut_triangles = asm_res.interior_cut_tris;
            scene->rebar_bar_count = asm_res.rebar_bars;
            scene->pieces = std::move(asm_res.pieces);
            scene->constraints = std::move(asm_res.constraints);
            std::vector<ConvexPoly3D> piece_polys = std::move(asm_res.polys);
            std::vector<PieceMeshStats> mesh_stats = std::move(asm_res.mesh_stats);

            const std::size_t n_pieces = scene->pieces.size();
            std::vector<Vec3f> pos(n_pieces), rot(n_pieces, {0, 0, 0}), vel(n_pieces, {0, 0, 0}), ang_vel(n_pieces, {0, 0, 0});
            std::vector<Vec3f> prev_vel(n_pieces, {0, 0, 0});
            for (std::size_t i = 0; i < n_pieces; ++i) pos[i] = scene->pieces[i].initial_pos;

            // 1. Level-1 Blast Wave breaks Voronoi glue constraints exceeding glue_strength_n!
            for (auto& c : scene->constraints) {
                const Vec3f mid = (pos[c.piece_a] + pos[c.piece_b]) * 0.5f;
                const float dist = len3(mid - blast_origin);
                if (dist < eff_blast_r) {
                    const float falloff = 1.0f - (dist / eff_blast_r);
                    const float stress = blast_force * falloff * falloff;
                    if (stress > c.strength_newtons) {
                        c.broken = true;
                        for (uint32_t k = 0; k < 2u; ++k) {
                            const uint32_t dsalt = (c.piece_a * 65537u + c.piece_b) * 2u + k;
                            scene->debris_positions.push_back({
                                mid.x + (hash_unit_f32(seed, dsalt, 61u) - 0.5f) * 1.5f,
                                ground_y + 0.10f,
                                mid.z + (hash_unit_f32(seed, dsalt, 62u) - 0.5f) * 1.5f,
                            });
                        }
                    }
                }
            }

            // 2. BFS structural support check from static foundation anchors
            std::vector<std::vector<uint32_t>> intact_adj(n_pieces);
            for (const auto& c : scene->constraints) {
                if (!c.broken) {
                    intact_adj[c.piece_a].push_back(c.piece_b);
                    intact_adj[c.piece_b].push_back(c.piece_a);
                }
            }
            std::vector<uint8_t> supported(n_pieces, 0u);
            std::queue<uint32_t> q;
            for (std::size_t i = 0; i < n_pieces; ++i) {
                if (scene->pieces[i].is_static_anchor) {
                    supported[i] = 1u;
                    q.push(static_cast<uint32_t>(i));
                }
            }
            while (!q.empty()) {
                const uint32_t u = q.front();
                q.pop();
                for (uint32_t v : intact_adj[u]) {
                    if (!supported[v]) { supported[v] = 1u; q.push(v); }
                }
            }

            // Blast release velocity of every chunk the blast cut off from the foundation
            for (std::size_t i = 0; i < n_pieces; ++i) {
                if (scene->pieces[i].is_static_anchor) continue;
                if (!supported[i]) {
                    const Vec3f d = pos[i] - blast_origin;
                    const float dist = std::max(0.4f, len3(d));
                    const float falloff = std::clamp(1.0f - dist / (eff_blast_r * 1.35f), 0.08f, 1.0f);
                    const float dv = std::min(16.5f, (blast_force * falloff) / std::max(90.0f, scene->pieces[i].mass_kg * 11.0f));
                    vel[i] = {(d.x / dist) * dv, (d.y / dist) * dv + 1.8f * falloff, (d.z / dist) * dv};
                    prev_vel[i] = vel[i];
                    ang_vel[i] = {
                        (hash_unit_f32(seed, static_cast<uint32_t>(i), 21u) - 0.5f) * 4.2f,
                        (hash_unit_f32(seed, static_cast<uint32_t>(i), 22u) - 0.5f) * 4.2f,
                        (hash_unit_f32(seed, static_cast<uint32_t>(i), 23u) - 0.5f) * 4.2f,
                    };
                }
            }

            // Per-piece frame trajectory buffer (supports dynamic mid-sim Level-2 shard spawning cleanly!).
            // Frame 0 is the rest pose; frame f is the state after f steps.
            std::vector<std::vector<SimFrameTransform>> traj(n_pieces);
            for (std::size_t i = 0; i < n_pieces; ++i) {
                traj[i].reserve(sim_frames);
                traj[i].push_back({pos[i], rot[i]});
            }
            const float dt = scene->dt;
            const bool do_rebar = rebar && (mat == "concrete"); // Re-fractured halves keep their exposed rebar
            const std::size_t kMaxDynamicSplits = 18;
            std::size_t splits_done = 0;

            // Splits piece `pi` in two at frame f (state arrays, meshes, pivots, trajectories and telemetry).
            // The parent keeps the half behind the cut plane; the half in front becomes a new piece, appended
            // last. Both halves get their own pivot (their centre of mass), and every frame recorded so far is
            // re-expressed for the new pivots, so before the split the two halves coincide exactly with the
            // unsplit chunk. Returns false, changing nothing, when the cut is degenerate.
            auto split_piece = [&](std::size_t pi, uint32_t f) -> bool {
                const uint32_t sp_salt = static_cast<uint32_t>(pi) * 4099u + f * 17u;
                const Vec3f cut_n = normalize({
                    hash_unit_f32(seed, sp_salt, 71u) - 0.5f,
                    (hash_unit_f32(seed, sp_salt, 72u) - 0.5f) * 0.6f,
                    hash_unit_f32(seed, sp_salt, 73u) - 0.5f,
                });
                HalfPoly ha, hb;
                if (!split_poly_through_origin(piece_polys[pi], cut_n, ha, hb)) return false;

                const Vec3f parent_rest = scene->pieces[pi].initial_pos;
                const Vec3f parent_pos = pos[pi];
                const Vec3f parent_rot = rot[pi];
                const Vec3f parent_vel = vel[pi];
                const Vec3f parent_sample = parent_rest - base_center;
                const float mass_a = std::max(5.0f, ha.vol * pal.density_kg_m3);
                const float mass_b = std::max(5.0f, hb.vol * pal.density_kg_m3);

                // Parent -> Level-2 half A, pivot moved to the centre of mass of the half.
                scene->interior_cut_triangles -= mesh_stats[pi].interior_tris;
                scene->rebar_bar_count -= mesh_stats[pi].rebar_bars;
                scene->pieces[pi].fracture_level = 2;
                scene->pieces[pi].half_extents = ha.he;
                scene->pieces[pi].mass_kg = mass_a;
                scene->pieces[pi].convex_hull_points = std::move(ha.hull);
                scene->pieces[pi].initial_pos = parent_rest + ha.com;
                mesh_stats[pi] = build_piece_mesh_from_poly(ha.poly, parent_sample + ha.com, pal, eff_noise, do_rebar,
                                                            seed + f, scene->pieces[pi]);
                scene->interior_cut_triangles += mesh_stats[pi].interior_tris;
                scene->rebar_bar_count += mesh_stats[pi].rebar_bars;
                piece_polys[pi] = std::move(ha.poly);

                // Level-2 half B: a brand-new piece released at frame f.
                FracturePiece child;
                child.id = static_cast<uint32_t>(scene->pieces.size());
                child.material = mat;
                child.half_extents = hb.he;
                child.mass_kg = mass_b;
                child.is_static_anchor = false;
                child.initial_pos = parent_rest + hb.com;
                child.final_pos = child.initial_pos;
                child.convex_hull_points = std::move(hb.hull);
                child.cluster_id = scene->pieces[pi].cluster_id;
                child.fracture_level = 2;
                child.dynamic_release_frame = static_cast<int32_t>(f);
                const PieceMeshStats child_stats = build_piece_mesh_from_poly(hb.poly, parent_sample + hb.com, pal, eff_noise,
                                                                              do_rebar, seed + f + 7u, child);
                scene->interior_cut_triangles += child_stats.interior_tris;
                scene->rebar_bar_count += child_stats.rebar_bars;

                // Trajectories recorded so far tracked the old pivot: shift them to the two new pivots.
                std::vector<SimFrameTransform> child_traj = traj[pi];
                for (auto& t : child_traj) t.pos = t.pos + rotate_euler_xyz(hb.com, t.rot_rad);
                for (auto& t : traj[pi]) t.pos = t.pos + rotate_euler_xyz(ha.com, t.rot_rad);
                child_traj.reserve(sim_frames);

                // Current state: same orientation and spin, a small momentum-conserving push apart.
                const Vec3f cut_w = rotate_euler_xyz(cut_n, parent_rot);
                const float sep_speed = 1.2f;
                const float inv_m = 1.0f / (mass_a + mass_b);
                const Vec3f child_vel = parent_vel + cut_w * (sep_speed * mass_a * inv_m);
                pos[pi] = parent_pos + rotate_euler_xyz(ha.com, parent_rot);
                vel[pi] = parent_vel - cut_w * (sep_speed * mass_b * inv_m);
                prev_vel[pi] = vel[pi];

                piece_polys.push_back(std::move(hb.poly));
                mesh_stats.push_back(child_stats);
                scene->pieces.push_back(std::move(child));
                supported.push_back(0u);
                pos.push_back(parent_pos + rotate_euler_xyz(hb.com, parent_rot));
                rot.push_back(parent_rot);
                vel.push_back(child_vel);
                prev_vel.push_back(child_vel);
                ang_vel.push_back(ang_vel[pi]);
                traj.push_back(std::move(child_traj));

                // Emit fresh micro-rubble impact dust/shards at collision point!
                for (uint32_t k = 0; k < 4u; ++k) {
                    scene->debris_positions.push_back({
                        parent_pos.x + (hash_unit_f32(seed, sp_salt * 4u + k, 81u) - 0.5f) * 1.4f,
                        ground_y + 0.08f,
                        parent_pos.z + (hash_unit_f32(seed, sp_salt * 4u + k, 82u) - 0.5f) * 1.4f,
                    });
                }
                ++splits_done;
                ++scene->impact_refracture_events;
                return true;
            };

#ifdef SEEDXEL_HAS_CYPHYS
            {
                cyphys::PhysicsWorldConfig pcfg;
                pcfg.workerThreads = 1;
                cyphys::PhysicsWorld world(pcfg);

                cyphys::BodyDesc gdesc;
                gdesc.motionType = cyphys::MotionType::Static;
                gdesc.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{50000.0f, 50000.0f, 500.0f});
                gdesc.transform = cyskalyr::WorldRigidTransform(
                    to_cy_pos({asm_res.center_world.x, ground_y - 5.0f, asm_res.center_world.z}),
                    cyskalyr::Quat::identity());
                gdesc.material.friction = 0.78f;
                gdesc.material.restitution = 0.14f;
                (void)world.createBody(gdesc);

                // Body origin = centre of mass of the piece; shape = its convex cell.
                auto create_piece_body = [&](std::size_t i, bool is_static, const cyskalyr::Quat& orientation,
                                             const cyskalyr::Vec3& angular_cy) -> cyphys::BodyId {
                    cyphys::BodyDesc bd;
                    bd.motionType = is_static ? cyphys::MotionType::Static : cyphys::MotionType::Dynamic;
                    bd.shape = make_cy_piece_shape(piece_polys[i], scene->pieces[i].half_extents);
                    bd.transform = cyskalyr::WorldRigidTransform(to_cy_pos(pos[i]), orientation);
                    bd.massOverride = scene->pieces[i].mass_kg;
                    bd.linearVelocity = is_static ? cyskalyr::Vec3::zero() : to_cy_vec(vel[i]);
                    bd.angularVelocity = is_static ? cyskalyr::Vec3::zero() : angular_cy;
                    bd.material.friction = 0.68f;
                    bd.material.restitution = 0.16f;
                    bd.linearDamping = 0.04f;
                    bd.angularDamping = 0.08f;
                    return world.createBody(bd);
                };

                std::vector<cyphys::BodyId> body_ids(n_pieces);
                std::vector<cyskalyr::Quat> cy_rot(n_pieces, cyskalyr::Quat::identity());
                for (std::size_t i = 0; i < n_pieces; ++i) {
                    body_ids[i] = create_piece_body(i, supported[i] != 0u, cyskalyr::Quat::identity(), to_cy_angular(ang_vel[i]));
                }

                // 3. Step 60Hz CyPhys World + Dynamic Level-2 Impact Re-Fracture!
                for (uint32_t f = 1; f < sim_frames; ++f) {
                    world.step(dt);
                    const std::size_t cur_n = scene->pieces.size();
                    std::vector<std::size_t> to_split;

                    for (std::size_t i = 0; i < cur_n; ++i) {
                        if (!supported[i]) {
                            const auto tf = world.getBodyTransform(body_ids[i]);
                            pos[i] = from_cy_pos(tf.translation);
                            cy_rot[i] = tf.rotation;
                            rot[i] = cy_quat_to_euler_sx(tf.rotation);
                            vel[i] = from_cy_vec(world.getBodyLinearVelocity(body_ids[i]));

                            // Detect sharp impact shock (ground slam or slab-on-slab collision!)
                            const float shock_dv = len3(vel[i] - prev_vel[i]);
                            if (dyn_refracture && f >= 4u && splits_done + to_split.size() < kMaxDynamicSplits &&
                                scene->pieces[i].fracture_level == 1u && scene->pieces[i].mass_kg > 40.0f &&
                                shock_dv >= refracture_dv && !piece_polys[i].empty()) {
                                to_split.push_back(i);
                            }
                            prev_vel[i] = vel[i];
                        }
                        traj[i].push_back({pos[i], rot[i]});
                    }

                    // Execute genuine 3D Voronoi half-space mid-simulation splitting on impacted chunks:
                    // the parent body is replaced by a body of half A and half B gets its own body, both with
                    // the orientation and spin of the parent, so mass and volume are conserved and the two
                    // (shrunk) hulls start side by side without overlapping.
                    for (std::size_t pi : to_split) {
                        const cyskalyr::Quat parent_q = cy_rot[pi];
                        const cyskalyr::Vec3 parent_w = world.getBodyAngularVelocity(body_ids[pi]);
                        if (!split_piece(pi, f)) continue;
                        const std::size_t child = scene->pieces.size() - 1u;
                        (void)world.destroyBody(body_ids[pi]);
                        body_ids[pi] = create_piece_body(pi, false, parent_q, parent_w);
                        body_ids.push_back(create_piece_body(child, false, parent_q, parent_w));
                        cy_rot.push_back(parent_q);
                    }
                }
                scene->used_cyphys = true;
            }
#else
            // Built-in fallback: every released piece is integrated on its own (semi-implicit Euler) against
            // the ground plane, tested with the lowest point of its convex hull for its current rotation.
            // There are no piece-to-piece collisions.
            for (uint32_t f = 1; f < sim_frames; ++f) {
                const std::size_t cur_n = scene->pieces.size();
                std::vector<std::size_t> to_split;
                for (std::size_t i = 0; i < cur_n; ++i) {
                    if (!supported[i]) {
                        vel[i].y -= 9.81f * dt;
                        pos[i] = pos[i] + vel[i] * dt;
                        rot[i] = rot[i] + ang_vel[i] * dt;
                        const float penetration = ground_y - (pos[i].y + lowest_hull_offset(scene->pieces[i], rot[i]));
                        if (penetration > 0.0f) {
                            pos[i].y += penetration;
                            const float impact_speed = (vel[i].y < 0.0f) ? -vel[i].y : 0.0f;
                            if (vel[i].y < 0.0f) vel[i].y = -vel[i].y * 0.22f;
                            vel[i].x *= 0.72f; vel[i].z *= 0.72f;
                            ang_vel[i] = ang_vel[i] * 0.65f;
                            if (dyn_refracture && f >= 4u && splits_done + to_split.size() < kMaxDynamicSplits &&
                                scene->pieces[i].fracture_level == 1u && scene->pieces[i].mass_kg > 40.0f &&
                                impact_speed * 1.22f >= refracture_dv && !piece_polys[i].empty()) {
                                to_split.push_back(i);
                            }
                        }
                        prev_vel[i] = vel[i];
                    }
                    traj[i].push_back({pos[i], rot[i]});
                }
                for (std::size_t pi : to_split) (void)split_piece(pi, f);
            }
#endif

            // 4. Pack rectangular frame_transforms [frame * final_n + piece] for USD & UE5 VAT playback!
            const std::size_t final_n = scene->pieces.size();
            scene->frame_transforms.resize(static_cast<std::size_t>(sim_frames) * final_n);
            for (uint32_t f = 0; f < sim_frames; ++f) {
                for (std::size_t i = 0; i < final_n; ++i) {
                    scene->frame_transforms[static_cast<std::size_t>(f) * final_n + i] = traj[i][f];
                }
            }

            // 5. Bake dual-material 3D Voronoi ruins mesh (standing jagged shell + fallen chunks + rebar + angular rubble!)
            auto m_pos = std::make_shared<std::vector<Vec3f>>();
            auto m_nrm = std::make_shared<std::vector<Vec3f>>();
            auto m_uvs = std::make_shared<std::vector<Vec2f>>();
            auto m_col = std::make_shared<std::vector<Vec3f>>();
            auto m_idx = std::make_shared<std::vector<uint32_t>>();

            for (std::size_t i = 0; i < final_n; ++i) {
                scene->pieces[i].final_pos = pos[i];
                scene->pieces[i].final_rot_rad = rot[i];
                scene->pieces[i].final_velocity = vel[i];
                scene->pieces[i].is_sleeping = supported[i] || (dot3(vel[i], vel[i]) < 0.05f);
                append_fracture_piece_world(scene->pieces[i], pos[i], rot[i], *m_pos, *m_nrm, *m_uvs, *m_col, *m_idx);
            }
            for (std::size_t d = 0; d < scene->debris_positions.size(); ++d) {
                const float r = 0.14f + 0.22f * hash_unit_f32(seed, static_cast<uint32_t>(d), 41u);
                append_rubble_shard(*m_pos, *m_nrm, *m_uvs, *m_col, *m_idx,
                                    scene->debris_positions[d],
                                    {0.4f * hash_unit_f32(seed, static_cast<uint32_t>(d), 42u),
                                     static_cast<float>(d) * 0.9f, 0.25f},
                                    {r, r * 0.65f, r * 0.85f},
                                    pal.interior_col * 0.92f);
            }

            auto ruins = std::make_shared<PolyMesh>();
            ruins->positions = m_pos; ruins->normals = m_nrm; ruins->uvs = m_uvs;
            ruins->colors = m_col; ruins->indices = m_idx;
            ruins->material_name = "SeedxelRuins_" + mat;
            ruins->residency = BufferResidency::CpuOnly;
            scene->baked_ruins_mesh = ruins;

            res.output = inputs.empty() ? GeometryContainer{} : inputs[0];
            res.output.destruction = std::move(scene);
            res.output.mesh = std::move(ruins);
            res.output.metadata["fracture_pattern"] = res.output.destruction->fracture_pattern;
            res.output.metadata["fracture_pieces"] = std::to_string(res.output.destruction->pieces.size());
            res.output.metadata["impact_refracture_events"] = std::to_string(res.output.destruction->impact_refracture_events);
            res.output.metadata["interior_cut_triangles"] = std::to_string(res.output.destruction->interior_cut_triangles);
            res.output.metadata["rebar_bar_count"] = std::to_string(res.output.destruction->rebar_bar_count);
            res.output.metadata["used_cyphys"] = res.output.destruction->used_cyphys ? "true" : "false";
            res.output.metadata["destruction_solver"] = res.output.destruction->used_cyphys
                ? "cyphys_convex_hulls" : "fallback_ground_plane_only";
            res.output.metadata["blast_radius_used_m"] = std::to_string(eff_blast_r);
            write_fracture_metadata(res.output, asm_res);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // ========================================================================
    // 3. physics.export_destruction_anim (Animated OpenUSD TimeSamples + UE5 VAT)
    // ========================================================================
    registry.register_op({
        "physics.export_destruction_anim",
        "Physics",
        "Exports a DestructionScene multi-frame cache as Animated OpenUSD (.usda TimeSamples at 60 FPS) AND a UE5 Rigid-Body VAT Pack (pos.png + rot.png + Chaos convex hulls JSON + multi-material rest.glb).",
        1,
        1,
        {
            {"output_prefix", "Output File Prefix", "Base path prefix without extension (writes .usda + _vat_*)", std::string("seedxel_destruction")},
            {"export_usda", "Export Animated USD", "1 = write <prefix>_anim.usda with per-frame TimeSamples", int64_t{1}},
            {"export_vat", "Export UE5 VAT Pack", "1 = write _vat_pos.png, _vat_rot.png, _vat_meta.json, _rest.glb", int64_t{1}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].destruction || inputs[0].destruction->empty()) {
                res.error = "physics.export_destruction_anim requires a DestructionScene on input 0";
                return res;
            }
            const auto& ds = *inputs[0].destruction;
            const std::string prefix = param_str(node, "output_prefix", "seedxel_destruction");
            const bool do_usda = (param_i64(node, "export_usda", 1) != 0);
            const bool do_vat = (param_i64(node, "export_vat", 1) != 0);

            res.output = inputs[0];
            std::string err;
            if (do_usda) {
                const std::string usda_path = prefix + "_anim.usda";
                if (!io::write_destruction_animated_usda(usda_path, ds, &err)) {
                    res.error = "Animated USD export failed: " + err;
                    return res;
                }
                res.output.metadata["exported_anim_usda"] = usda_path;
            }
            if (do_vat) {
                io::VatExportResult vat_res;
                if (!io::write_destruction_vat_pack(prefix, ds, &vat_res, &err)) {
                    res.error = "UE5 VAT pack export failed: " + err;
                    return res;
                }
                res.output.metadata["exported_vat_pos"] = vat_res.pos_texture_path;
                res.output.metadata["exported_vat_rot"] = vat_res.rot_texture_path;
                res.output.metadata["exported_vat_meta"] = vat_res.metadata_json_path;
                res.output.metadata["exported_vat_rest_glb"] = vat_res.rest_glb_path;
            }
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // ========================================================================
    // 4. physics.drop_to_ground (Physically settle scattered props onto the terrain)
    // ========================================================================
    registry.register_op({
        "physics.drop_to_ground",
        "Physics",
        "Settles every point of the PointCloud onto the terrain. The first max_sim_bodies points are dropped from drop_height_m as rigid boxes of half-size prop_radius_m and collide with the heightfield and with each other (CyPhys; without it they settle vertically); all remaining points, and bodies still moving when sim_steps runs out, are snapped to the bilinearly sampled terrain height. Without a heightfield the ground is the plane y = 0. Counts are reported in the physics_* metadata.",
        1,
        1,
        {
            {"drop_height_m", "Drop Height (m)", "Initial lift above terrain before physical drop", 3.5},
            {"sim_steps", "Sim Steps (60 Hz)", "Step budget; the simulation stops earlier once every body is at rest (a 3.5 m drop needs about 1 s of fall plus settling)", int64_t{240}},
            {"prop_radius_m", "Prop Radius (m)", "Collision half-size of each settled object", 0.45},
            {"max_sim_bodies", "Max Simulated Bodies", "Points simulated as rigid bodies (0..4096, in point order); the others are snapped to the terrain", int64_t{256}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].points || inputs[0].points->count() == 0) {
                res.error = "physics.drop_to_ground requires a non-empty PointCloud on input 0";
                return res;
            }
            const auto& in_pts = *inputs[0].points;
            const float lift = static_cast<float>(std::clamp(param_f64(node, "drop_height_m", 3.5), 0.1, 50.0));
            const uint32_t steps = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_steps", 240), 10, 600));
            const float rad = static_cast<float>(std::clamp(param_f64(node, "prop_radius_m", 0.45), 0.05, 5.0));
            const std::size_t max_bodies = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_sim_bodies", 256), 0, 4096));

            // One ground for everything: the 'height' layer of the heightfield, sampled bilinearly.
            FloatColumnPtr hcol;
            const Heightfield* hf = inputs[0].heightfield.get();
            bool has_ground = false;
            if (hf && !hf->empty()) {
                std::string hf_err;
                hcol = resolve_heightfield_cpu(*hf, "height", ctx, &res.pcie_download_bytes, &hf_err);
                if (!hcol || hcol->size() < static_cast<std::size_t>(hf->width) * hf->height) {
                    res.error = "physics.drop_to_ground could not resolve the 'height' layer of the input heightfield";
                    if (!hf_err.empty()) res.error += ": " + hf_err;
                    return res;
                }
                has_ground = true;
            }
            auto sample_ground = [&](float wx, float wz) -> float {
                if (!has_ground || !std::isfinite(wx) || !std::isfinite(wz)) return 0.0f;
                const uint32_t w = hf->width, h = hf->height;
                const float fx = (hf->world_size_x > 0.0f) ? std::clamp(wx / hf->world_size_x, 0.0f, 1.0f) * static_cast<float>(w - 1u) : 0.0f;
                const float fz = (hf->world_size_z > 0.0f) ? std::clamp(wz / hf->world_size_z, 0.0f, 1.0f) * static_cast<float>(h - 1u) : 0.0f;
                const uint32_t x0 = std::min(static_cast<uint32_t>(fx), w - 1u);
                const uint32_t z0 = std::min(static_cast<uint32_t>(fz), h - 1u);
                const uint32_t x1 = std::min(x0 + 1u, w - 1u);
                const uint32_t z1 = std::min(z0 + 1u, h - 1u);
                const float tx = fx - static_cast<float>(x0);
                const float tz = fz - static_cast<float>(z0);
                const auto& hv = *hcol;
                const float h00 = hv[static_cast<std::size_t>(z0) * w + x0];
                const float h10 = hv[static_cast<std::size_t>(z0) * w + x1];
                const float h01 = hv[static_cast<std::size_t>(z1) * w + x0];
                const float h11 = hv[static_cast<std::size_t>(z1) * w + x1];
                const float a = h00 + (h10 - h00) * tx;
                const float b = h01 + (h11 - h01) * tx;
                return a + (b - a) * tz;
            };
            auto is_finite_pt = [](const Vec3f& p) {
                return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
            };

            auto out_pos = std::make_shared<std::vector<Vec3f>>(*in_pts.positions);
            const std::size_t n_pts = out_pos->size();
            const std::size_t sim_n = std::min(n_pts, max_bodies);
            std::size_t simulated = 0;  // Points that were actually dropped as bodies
            std::size_t unsettled = 0;  // Simulated points still moving at the end of the step budget (snapped)
            std::size_t skipped_non_finite = 0;
            uint32_t steps_run = 0;
            bool used_cyphys = false;

#ifdef SEEDXEL_HAS_CYPHYS
            if (sim_n > 0) {
                cyphys::PhysicsWorldConfig pcfg;
                pcfg.workerThreads = 1;
                cyphys::PhysicsWorld world(pcfg);

                // Extent of the simulated points (finite ones only).
                float min_x = std::numeric_limits<float>::max(), max_x = -std::numeric_limits<float>::max();
                float min_z = std::numeric_limits<float>::max(), max_z = -std::numeric_limits<float>::max();
                std::size_t finite_n = 0;
                for (std::size_t i = 0; i < sim_n; ++i) {
                    const Vec3f& p = (*out_pos)[i];
                    if (!is_finite_pt(p)) continue;
                    min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
                    min_z = std::min(min_z, p.z); max_z = std::max(max_z, p.z);
                    ++finite_n;
                }

                if (finite_n > 0) {
                    // Static ground: the heightfield itself (cropped to the simulated area), or a flat slab.
                    bool ground_built = false;
                    if (has_ground && hf->width >= 2u && hf->height >= 2u && hf->world_size_x > 0.0f && hf->world_size_z > 0.0f) {
                        const float csx = hf->cell_size_x(), csz = hf->cell_size_z();
                        const float margin = 4.0f + 4.0f * rad;
                        const float last_x = static_cast<float>(hf->width - 1u), last_z = static_cast<float>(hf->height - 1u);
                        uint32_t gx0 = static_cast<uint32_t>(std::clamp(std::floor((min_x - margin) / csx) - 2.0f, 0.0f, last_x));
                        uint32_t gx1 = static_cast<uint32_t>(std::clamp(std::ceil((max_x + margin) / csx) + 2.0f, 0.0f, last_x));
                        uint32_t gz0 = static_cast<uint32_t>(std::clamp(std::floor((min_z - margin) / csz) - 2.0f, 0.0f, last_z));
                        uint32_t gz1 = static_cast<uint32_t>(std::clamp(std::ceil((max_z + margin) / csz) + 2.0f, 0.0f, last_z));
                        if (gx1 <= gx0) { if (gx0 > 0u) --gx0; else gx1 = gx0 + 1u; }
                        if (gz1 <= gz0) { if (gz0 > 0u) --gz0; else gz1 = gz0 + 1u; }
                        // Bound the collision grid (about 1M samples): coarser cells beyond that. The grid
                        // always reaches gx1 / gz1 (its last row and column reuse the last source sample).
                        uint32_t stride = 1u;
                        auto grid_count = [&](uint32_t span) -> uint32_t { return (span + stride - 1u) / stride + 1u; };
                        while (static_cast<uint64_t>(grid_count(gx1 - gx0)) * static_cast<uint64_t>(grid_count(gz1 - gz0)) > 1048576ull) {
                            ++stride;
                        }
                        const uint32_t cnx = grid_count(gx1 - gx0);
                        const uint32_t cnz = grid_count(gz1 - gz0);
                        if (cnx >= 2u && cnz >= 2u) {
                            std::vector<float> samples(static_cast<std::size_t>(cnx) * cnz);
                            const auto& hv = *hcol;
                            for (uint32_t iz = 0; iz < cnz; ++iz) {
                                const uint32_t src_z = std::min(gz0 + iz * stride, gz1);
                                for (uint32_t ix = 0; ix < cnx; ++ix) {
                                    const uint32_t src_x = std::min(gx0 + ix * stride, gx1);
                                    const float hm = hv[static_cast<std::size_t>(src_z) * hf->width + src_x];
                                    samples[static_cast<std::size_t>(iz) * cnx + ix] = std::isfinite(hm) ? hm * 100.0f : 0.0f;
                                }
                            }
                            // CyPhys heightfield: grid in its local XY plane (Seedxel X and Z), heights along +Z (Seedxel Y).
                            cyphys::BodyDesc gdesc;
                            gdesc.motionType = cyphys::MotionType::Static;
                            gdesc.shape = std::make_shared<cyphys::HeightFieldShape>(
                                cnx, cnz, csx * static_cast<float>(stride) * 100.0f, csz * static_cast<float>(stride) * 100.0f,
                                std::move(samples));
                            gdesc.transform = cyskalyr::WorldRigidTransform(
                                cyskalyr::DVec3{static_cast<double>(gx0) * static_cast<double>(csx) * 100.0,
                                                static_cast<double>(gz0) * static_cast<double>(csz) * 100.0, 0.0},
                                cyskalyr::Quat::identity());
                            gdesc.material.friction = 0.8f;
                            gdesc.material.restitution = 0.1f;
                            (void)world.createBody(gdesc);
                            ground_built = true;
                        }
                    }
                    if (!ground_built) {
                        // Flat slab with its top on the sampled ground level (y = 0 without a heightfield).
                        const float cx = 0.5f * (min_x + max_x), cz = 0.5f * (min_z + max_z);
                        const float flat_y = sample_ground(cx, cz);
                        const float half_span = 0.5f * std::max(max_x - min_x, max_z - min_z) + 50.0f;
                        cyphys::BodyDesc gdesc;
                        gdesc.motionType = cyphys::MotionType::Static;
                        gdesc.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{half_span * 100.0f, half_span * 100.0f, 100.0f});
                        gdesc.transform = cyskalyr::WorldRigidTransform(to_cy_pos({cx, flat_y - 1.0f, cz}), cyskalyr::Quat::identity());
                        gdesc.material.friction = 0.8f;
                        gdesc.material.restitution = 0.1f;
                        (void)world.createBody(gdesc);
                    }

                    // Each prop is a box of half-size prop_radius_m: unlike a sphere, which keeps rolling down
                    // any slope, a box comes to rest by friction close to where it lands.
                    std::vector<cyphys::BodyId> bodies(sim_n);
                    std::vector<uint8_t> has_body(sim_n, 0u);
                    const std::shared_ptr<const cyphys::Shape> prop_shape =
                        std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{rad * 100.0f, rad * 100.0f, rad * 100.0f});
                    for (std::size_t i = 0; i < sim_n; ++i) {
                        const Vec3f& p = (*out_pos)[i];
                        if (!is_finite_pt(p)) continue;
                        cyphys::BodyDesc bdesc;
                        bdesc.motionType = cyphys::MotionType::Dynamic;
                        bdesc.shape = prop_shape;
                        bdesc.transform = cyskalyr::WorldRigidTransform(
                            to_cy_pos({p.x, sample_ground(p.x, p.z) + rad + lift, p.z}), cyskalyr::Quat::identity());
                        bdesc.massOverride = 35.0f;
                        bdesc.material.friction = 0.8f;
                        bdesc.material.restitution = 0.1f;
                        bdesc.linearDamping = 0.2f;
                        bdesc.angularDamping = 2.0f;
                        bodies[i] = world.createBody(bdesc);
                        has_body[i] = 1u;
                        ++simulated;
                    }

                    // Step until every body is at rest (asleep, or slower than 5 cm/s for 12 steps in a row)
                    // or the step budget ends.
                    auto is_calm = [&](std::size_t i) -> bool {
                        if (world.isBodySleeping(bodies[i])) return true;
                        const cyskalyr::Vec3 v = world.getBodyLinearVelocity(bodies[i]);
                        return (v.x * v.x + v.y * v.y + v.z * v.z) <= 25.0f;
                    };
                    uint32_t calm_steps = 0;
                    for (uint32_t s = 0; s < steps; ++s) {
                        world.step(1.0f / 60.0f);
                        ++steps_run;
                        bool all_calm = true;
                        for (std::size_t i = 0; i < sim_n; ++i) {
                            if (has_body[i] && !is_calm(i)) { all_calm = false; break; }
                        }
                        calm_steps = all_calm ? calm_steps + 1u : 0u;
                        if (calm_steps >= 12u) break;
                    }

                    for (std::size_t i = 0; i < sim_n; ++i) {
                        if (!has_body[i]) continue;
                        const Vec3f sim_p = from_cy_pos(world.getBodyTransform(bodies[i]).translation);
                        if (!is_finite_pt(sim_p)) {
                            // Solver blew up for this body: keep the point where it was, on the ground.
                            (*out_pos)[i].y = sample_ground((*out_pos)[i].x, (*out_pos)[i].z);
                            ++unsettled;
                            continue;
                        }
                        const float g = sample_ground(sim_p.x, sim_p.z);
                        if (is_calm(i)) {
                            // Resting on the terrain (the centre of a box lying on a slope is up to rad / cos(slope)
                            // above it): exactly on the terrain. Resting on another prop: on top of it.
                            const float base = sim_p.y - rad;
                            (*out_pos)[i] = {sim_p.x, (base - g <= rad) ? g : base, sim_p.z};
                        } else {
                            // Still moving when the budget ran out: do not leave it in mid-air.
                            (*out_pos)[i] = {sim_p.x, g, sim_p.z};
                            ++unsettled;
                        }
                    }
                    used_cyphys = true;
                }
            }
#else
            // Built-in fallback: each simulated point falls straight down from drop_height_m and bounces on
            // the terrain under it until it is at rest or the step budget ends (no sideways motion, no
            // prop-to-prop collisions). Either way it ends on the terrain.
            (void)rad;
            for (std::size_t i = 0; i < sim_n; ++i) {
                Vec3f& p = (*out_pos)[i];
                if (!is_finite_pt(p)) continue;
                const float g = sample_ground(p.x, p.z);
                float y = g + lift;
                float vy = 0.0f;
                bool settled = false;
                uint32_t used = 0;
                for (uint32_t s = 0; s < steps && !settled; ++s) {
                    vy -= 9.81f / 60.0f;
                    y += vy / 60.0f;
                    ++used;
                    if (y <= g) {
                        y = g;
                        if (vy > -0.6f) settled = true;
                        else vy = -vy * 0.1f;
                    }
                }
                steps_run = std::max(steps_run, used);
                ++simulated;
                if (!settled) ++unsettled;
                p.y = g;
            }
#endif

            // Every point beyond the simulated ones is snapped to the same ground. Non-finite points are left
            // untouched and counted.
            for (std::size_t i = 0; i < n_pts; ++i) {
                Vec3f& p = (*out_pos)[i];
                if (!is_finite_pt(p)) { ++skipped_non_finite; continue; }
                if (i >= sim_n) p.y = sample_ground(p.x, p.z);
            }
            const std::size_t settled = simulated - unsettled;

            auto pts = std::make_shared<PointCloud>(in_pts);
            pts->positions = out_pos;
            res.output = inputs[0];
            res.output.points = std::move(pts);
            res.output.metadata["physics_total_points"] = std::to_string(n_pts);
            res.output.metadata["physics_simulated_points"] = std::to_string(simulated);
            res.output.metadata["physics_settled_points"] = std::to_string(settled);
            res.output.metadata["physics_snapped_points"] = std::to_string(n_pts - skipped_non_finite - settled);
            res.output.metadata["physics_unsettled_points"] = std::to_string(unsettled);
            res.output.metadata["physics_max_sim_bodies"] = std::to_string(max_bodies);
            res.output.metadata["physics_non_finite_points"] = std::to_string(skipped_non_finite);
            res.output.metadata["physics_sim_steps_run"] = std::to_string(steps_run);
            res.output.metadata["physics_ground"] = has_ground ? "heightfield_bilinear" : "plane_y0";
            res.output.metadata["used_cyphys"] = used_cyphys ? "true" : "false";
            res.output.metadata["drop_to_ground_cyphys"] = used_cyphys ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
