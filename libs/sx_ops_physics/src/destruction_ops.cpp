#include "sx/ops/physics_ops.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <queue>
#include <unordered_map>

#ifdef SEEDXEL_HAS_CYPHYS
#include <cyphys/collision/Primitives.h>
#include <cyphys/world/PhysicsWorld.h>
#endif

namespace sx::ops {

namespace {

constexpr float kPi = 3.14159265358979323846f;

float dot3(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float len3(const Vec3f& a) { return std::sqrt(dot3(a, a)); }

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

// Clips polyhedron to the half-space dot(x - plane_pt, plane_nrm) <= 0 and closes the cut with an interior cap face!
void clip_polyhedron_halfspace(ConvexPoly3D& poly, const Vec3f& plane_pt, const Vec3f& plane_nrm_in) {
    if (poly.faces.empty()) return;
    const Vec3f nrm = normalize(plane_nrm_in);
    constexpr float kEps = 1e-5f;

    std::vector<PolyFace3D> next_faces;
    next_faces.reserve(poly.faces.size() + 1);
    std::vector<Vec3f> cap_pts;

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
            const bool a_in = (da <= kEps);
            const bool b_in = (db <= kEps);

            if (a_in) {
                out.push_back(a);
                if (std::abs(da) <= kEps * 4.0f) cap_pts.push_back(a);
            }
            if (a_in != b_in) {
                const float denom = da - db;
                if (std::abs(denom) > 1e-8f) {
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
            if (clean.empty() || len3(v - clean.back()) > 1e-4f) clean.push_back(v);
        }
        if (clean.size() >= 2 && len3(clean.front() - clean.back()) <= 1e-4f) clean.pop_back();
        if (clean.size() >= 3) {
            next_faces.push_back({std::move(clean), f.normal, f.is_interior});
        }
    }

    // Build exact CCW cap face on the cutting plane if the plane actually sliced through the polyhedron
    std::vector<Vec3f> unique_cap;
    for (const auto& p : cap_pts) {
        bool dup = false;
        for (const auto& q : unique_cap) {
            if (len3(p - q) < 2e-4f) { dup = true; break; }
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

void build_piece_mesh_from_poly(const ConvexPoly3D& poly,
                                const Vec3f& com,
                                const MaterialPalette& pal,
                                float interior_noise_m,
                                bool add_rebar,
                                uint32_t seed,
                                FracturePiece& fp,
                                uint32_t& out_interior_tris,
                                uint32_t& out_rebar_bars) {
    fp.local_positions.clear();
    fp.local_normals.clear();
    fp.local_uvs.clear();
    fp.local_colors.clear();
    fp.local_indices.clear();
    fp.tri_is_interior.clear();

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
        if (is_int) ++out_interior_tris;
    };

    int rebar_placed = 0;
    for (std::size_t fi = 0; fi < poly.faces.size(); ++fi) {
        const auto& f = poly.faces[fi];
        if (f.verts.size() < 3) continue;

        const Vec3f up = (std::abs(f.normal.y) < 0.9f) ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0};
        const Vec3f t_axis = normalize(cross3(up, f.normal));
        const Vec3f b_axis = normalize(cross3(f.normal, t_axis));

        auto proj_uv = [&](const Vec3f& wp) -> Vec2f {
            return {dot3(wp, t_axis) * 0.35f, dot3(wp, b_axis) * 0.35f};
        };

        // Subtle per-piece color variation so individual fractured shards read clearly!
        const float tone = 0.92f + 0.16f * hash_unit_f32(seed, fp.id * 37u + static_cast<uint32_t>(fi), 5u);
        const Vec3f col = (f.is_interior ? pal.interior_col : pal.exterior_col) * tone;

        if (!f.is_interior || interior_noise_m <= 1e-4f) {
            const Vec3f v0 = f.verts[0] - com;
            const Vec2f u0 = proj_uv(f.verts[0]);
            for (std::size_t i = 1; i + 1 < f.verts.size(); ++i) {
                emit_tri(v0, f.verts[i] - com, f.verts[i + 1] - com,
                         u0, proj_uv(f.verts[i]), proj_uv(f.verts[i + 1]), col, f.is_interior);
            }
        } else {
            // Subdivide interior fracture plane into centroid + inner ring and apply 3D FBM displacement!
            // Boundary edges stay flush with exterior walls -> zero gaps, genuine jagged rock/concrete relief!
            Vec3f f_cen{0, 0, 0};
            for (const auto& v : f.verts) f_cen = f_cen + v;
            f_cen = f_cen * (1.0f / static_cast<float>(f.verts.size()));

            const float c_disp = fbm3(f_cen * 2.8f, seed + 101u) * interior_noise_m;
            const Vec3f cen_l = (f_cen + f.normal * c_disp) - com;
            const Vec2f cen_uv = proj_uv(f_cen);

            const std::size_t nv = f.verts.size();
            std::vector<Vec3f> ring_l(nv);
            std::vector<Vec2f> ring_uv(nv);
            for (std::size_t i = 0; i < nv; ++i) {
                const Vec3f mid = f.verts[i] * 0.45f + f_cen * 0.55f;
                const float md = fbm3(mid * 3.1f, seed + 211u) * interior_noise_m * 0.75f;
                ring_l[i] = (mid + f.normal * md) - com;
                ring_uv[i] = proj_uv(mid);
            }
            for (std::size_t i = 0; i < nv; ++i) {
                const std::size_t j = (i + 1) % nv;
                const Vec3f bi = f.verts[i] - com, bj = f.verts[j] - com;
                const Vec2f ubi = proj_uv(f.verts[i]), ubj = proj_uv(f.verts[j]);
                // Inner triangle to centroid
                emit_tri(cen_l, ring_l[i], ring_l[j], cen_uv, ring_uv[i], ring_uv[j], col * 0.94f, true);
                // Outer quad (2 tris) from inner displaced ring to flush boundary edge
                emit_tri(ring_l[i], bi, bj, ring_uv[i], ubi, ubj, col, true);
                emit_tri(ring_l[i], bj, ring_l[j], ring_uv[i], ubj, ring_uv[j], col * 0.97f, true);
            }

            // Optional protruding bent steel rebar rods on reinforced concrete fracture faces!
            if (add_rebar && rebar_placed < 2 && hash_unit_f32(seed, fp.id * 97u + static_cast<uint32_t>(fi), 19u) < 0.45f) {
                const float rod_len = 0.28f + 0.42f * hash_unit_f32(seed, fp.id * 53u + static_cast<uint32_t>(fi), 23u);
                const float bend_y = (hash_unit_f32(seed, fp.id * 71u + static_cast<uint32_t>(fi), 29u) - 0.5f) * 0.65f;
                const float bend_x = (hash_unit_f32(seed, fp.id * 83u + static_cast<uint32_t>(fi), 31u) - 0.5f) * 0.65f;
                const Vec3f rod_dir = normalize(f.normal + t_axis * bend_x + b_axis * bend_y);
                const Vec3f rod_center = (f_cen - com) + rod_dir * (rod_len * 0.45f);
                const float yaw = std::atan2(rod_dir.x, rod_dir.z);
                const float pitch = -std::asin(std::clamp(rod_dir.y, -1.0f, 1.0f));
                append_local_box_colored(fp, rod_center, {pitch, yaw, 0.0f}, {0.018f, 0.018f, rod_len * 0.5f},
                                         {0.25f, 0.17f, 0.13f}, true);
                fp.has_rebar = true;
                ++rebar_placed;
                ++out_rebar_bars;
            }
        }
    }
}

// ============================================================================
// Exact 3D Voronoi Half-Space Cell Generator with Early-Out & Anisotropy
// ============================================================================
std::vector<ConvexPoly3D> compute_voronoi_cells_for_slab(const Vec3f& slab_min,
                                                         const Vec3f& slab_max,
                                                         const std::vector<Vec3f>& raw_sites,
                                                         const Vec3f& aniso_scale) {
    if (raw_sites.empty()) return {};
    const std::size_t ns = raw_sites.size();
    std::vector<Vec3f> s_sites(ns);
    for (std::size_t i = 0; i < ns; ++i) {
        s_sites[i] = {raw_sites[i].x * aniso_scale.x, raw_sites[i].y * aniso_scale.y, raw_sites[i].z * aniso_scale.z};
    }
    const Vec3f smin{slab_min.x * aniso_scale.x, slab_min.y * aniso_scale.y, slab_min.z * aniso_scale.z};
    const Vec3f smax{slab_max.x * aniso_scale.x, slab_max.y * aniso_scale.y, slab_max.z * aniso_scale.z};
    const Vec3f inv_aniso{1.0f / aniso_scale.x, 1.0f / aniso_scale.y, 1.0f / aniso_scale.z};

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
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

        for (const auto& [d2, j] : order) {
            if (poly.empty()) break;
            const float max_r = poly_max_dist_to(poly, s_sites[i]);
            if (std::sqrt(d2) > 2.02f * max_r) break; // Mathematically exact Voronoi early-out!
            const Vec3f mid = (s_sites[i] + s_sites[j]) * 0.5f;
            const Vec3f nrm = s_sites[j] - s_sites[i];
            clip_polyhedron_halfspace(poly, mid, nrm);
        }
        if (!poly.empty()) {
            if (aniso_scale.x != 1.0f || aniso_scale.y != 1.0f || aniso_scale.z != 1.0f) {
                scale_polyhedron(poly, inv_aniso);
            }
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

std::vector<Vec3f> generate_sites_for_slab(const SlabDef& slab,
                                           const std::string& mat,
                                           const Vec3f& impact_pt,
                                           uint32_t seed,
                                           uint32_t slab_salt) {
    const Vec3f sz = slab.mx - slab.mn;
    const Vec3f cen = (slab.mn + slab.mx) * 0.5f;
    const int n_sites = std::max(3, slab.target_sites);
    std::vector<Vec3f> sites;
    sites.reserve(static_cast<std::size_t>(n_sites));

    if (mat == "glass") {
        // Radial spiderweb pattern: concentric rings x radial rays centered on closest point to impact!
        const Vec3f local_imp{
            std::clamp(impact_pt.x, slab.mn.x + 0.05f, slab.mx.x - 0.05f),
            std::clamp(impact_pt.y, slab.mn.y + 0.05f, slab.mx.y - 0.05f),
            std::clamp(impact_pt.z, slab.mn.z + 0.05f, slab.mx.z - 0.05f),
        };
        // Find the 2 widest slab axes for the glass pane plane
        int ax_thin = (sz.x <= sz.y && sz.x <= sz.z) ? 0 : ((sz.y <= sz.z) ? 1 : 2);
        const int a1 = (ax_thin + 1) % 3, a2 = (ax_thin + 2) % 3;
        auto getc = [](const Vec3f& v, int a) { return a == 0 ? v.x : (a == 1 ? v.y : v.z); };
        auto setc = [](Vec3f& v, int a, float val) { if (a == 0) v.x = val; else if (a == 1) v.y = val; else v.z = val; };

        const float span1 = getc(sz, a1), span2 = getc(sz, a2);
        const float max_rad = std::sqrt(span1 * span1 + span2 * span2) * 0.65f;
        const int rings = std::clamp(n_sites / 5, 2, 5);
        const int spokes = std::max(4, n_sites / rings);

        sites.push_back(local_imp);
        for (int r = 1; r <= rings; ++r) {
            const float rf = static_cast<float>(r) / static_cast<float>(rings);
            const float rad = max_rad * (0.14f + 0.86f * rf * rf); // Tighter rings near impact!
            for (int k = 0; k < spokes; ++k) {
                const uint32_t st = slab_salt * 997u + static_cast<uint32_t>(r * 31 + k);
                const float ang = (static_cast<float>(k) + 0.25f * (hash_unit_f32(seed, st, 1u) - 0.5f) + 0.35f * static_cast<float>(r)) *
                                  (2.0f * kPi / static_cast<float>(spokes));
                Vec3f pt = local_imp;
                setc(pt, a1, std::clamp(getc(local_imp, a1) + std::cos(ang) * rad, slab.mn.x * (a1 == 0) + slab.mn.y * (a1 == 1) + slab.mn.z * (a1 == 2),
                                        slab.mx.x * (a1 == 0) + slab.mx.y * (a1 == 1) + slab.mx.z * (a1 == 2)));
                setc(pt, a2, std::clamp(getc(local_imp, a2) + std::sin(ang) * rad, slab.mn.x * (a2 == 0) + slab.mn.y * (a2 == 1) + slab.mn.z * (a2 == 2),
                                        slab.mx.x * (a2 == 0) + slab.mx.y * (a2 == 1) + slab.mx.z * (a2 == 2)));
                setc(pt, ax_thin, getc(cen, ax_thin));
                sites.push_back(pt);
            }
        }
        return sites;
    }

    if (mat == "brick") {
        // Running-bond staggered masonry courses (alternating half-brick offset per row!)
        const int rows = std::max(2, static_cast<int>(std::round(std::sqrt(static_cast<float>(n_sites) * 0.9f))));
        const int cols = std::max(2, (n_sites + rows - 1) / rows);
        const bool wall_along_x = (sz.x >= sz.z);
        for (int r = 0; r < rows; ++r) {
            const float ty = (static_cast<float>(r) + 0.5f) / static_cast<float>(rows);
            const float stagger = (r % 2 == 1) ? 0.5f : 0.0f;
            for (int c = 0; c < cols; ++c) {
                const uint32_t st = slab_salt * 733u + static_cast<uint32_t>(r * 64 + c);
                const float tc = std::clamp((static_cast<float>(c) + 0.5f + stagger * 0.65f + (hash_unit_f32(seed, st, 1u) - 0.5f) * 0.14f) /
                                                static_cast<float>(cols), 0.04f, 0.96f);
                const float jy = (hash_unit_f32(seed, st, 2u) - 0.5f) * 0.05f / static_cast<float>(rows);
                Vec3f pt;
                if (wall_along_x) {
                    pt = {slab.mn.x + tc * sz.x, slab.mn.y + std::clamp(ty + jy, 0.04f, 0.96f) * sz.y, cen.z};
                } else {
                    pt = {cen.x, slab.mn.y + std::clamp(ty + jy, 0.04f, 0.96f) * sz.y, slab.mn.z + tc * sz.z};
                }
                sites.push_back(pt);
            }
        }
        return sites;
    }

    // Concrete & Wood: 55% impact-clustered Voronoi sites + 45% stratified structural sites!
    const int n_imp = (mat == "concrete") ? (n_sites * 55) / 100 : (n_sites * 35) / 100;
    const Vec3f clamped_imp{
        std::clamp(impact_pt.x, slab.mn.x, slab.mx.x),
        std::clamp(impact_pt.y, slab.mn.y, slab.mx.y),
        std::clamp(impact_pt.z, slab.mn.z, slab.mx.z),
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
    return sites;
}

// ============================================================================
// Build Fractured Pieces + Voronoi Adjacency Graph from Building or PolyMesh!
// ============================================================================
struct FracturedAssembly {
    std::vector<ConvexPoly3D> polys;
    std::vector<FracturePiece> pieces;
    std::vector<BreakableConstraint> constraints;
    Vec3f bounds_min{0, 0, 0};
    Vec3f bounds_max{0, 0, 0};
    Vec3f impact_origin{0, 0, 0};
    uint32_t interior_cut_tris = 0;
    uint32_t rebar_bars = 0;
    std::string pattern_name;
};

FracturedAssembly build_material_fracture_assembly(const std::vector<GeometryContainer>& inputs,
                                                   int64_t building_index,
                                                   bool use_input_mesh,
                                                   const std::string& mat,
                                                   uint32_t target_pieces,
                                                   float interior_noise_m,
                                                   bool rebar_enabled,
                                                   float glue_strength_n,
                                                   uint32_t seed,
                                                   const Vec3f* custom_impact_offset = nullptr) {
    FracturedAssembly out;
    const MaterialPalette pal = get_material_palette(mat);
    out.pattern_name = pal.pattern_name;
    const float eff_noise = (interior_noise_m >= 0.0f) ? interior_noise_m : pal.default_noise_m;
    const bool do_rebar = rebar_enabled && (mat == "concrete");

    Vec3f base_center{0.0f, 0.0f, 0.0f};
    float bw = 12.0f, bh = 12.0f, bd = 10.0f;
    bool solid_mesh_mode = false;

    if (use_input_mesh && !inputs.empty() && inputs[0].mesh && inputs[0].mesh->positions && !inputs[0].mesh->positions->empty()) {
        const Bounds3f b = inputs[0].mesh->compute_bounds();
        base_center = {(b.min_pt.x + b.max_pt.x) * 0.5f, b.min_pt.y, (b.min_pt.z + b.max_pt.z) * 0.5f};
        bw = std::max(0.5f, b.max_pt.x - b.min_pt.x);
        bh = std::max(0.5f, b.max_pt.y - b.min_pt.y);
        bd = std::max(0.5f, b.max_pt.z - b.min_pt.z);
        solid_mesh_mode = true;
    } else if (!inputs.empty() && inputs[0].city && !inputs[0].city->buildings.empty() && building_index >= 0) {
        const std::size_t idx = std::min<std::size_t>(static_cast<std::size_t>(building_index),
                                                      inputs[0].city->buildings.size() - 1);
        const auto& b = inputs[0].city->buildings[idx];
        base_center = b.center;
        bw = std::max(4.0f, b.width_m);
        bh = std::max(4.0f, static_cast<float>(b.floors) * b.floor_height_m);
        bd = std::max(4.0f, b.depth_m);
    } else if (building_index >= 0 && !inputs.empty() && inputs[0].mesh && inputs[0].mesh->positions && !inputs[0].mesh->positions->empty()) {
        const Bounds3f b = inputs[0].mesh->compute_bounds();
        base_center = {(b.min_pt.x + b.max_pt.x) * 0.5f, b.min_pt.y, (b.min_pt.z + b.max_pt.z) * 0.5f};
        bw = std::max(0.5f, b.max_pt.x - b.min_pt.x);
        bh = std::max(0.5f, b.max_pt.y - b.min_pt.y);
        bd = std::max(0.5f, b.max_pt.z - b.min_pt.z);
        solid_mesh_mode = true;
    }

    out.bounds_min = {base_center.x - bw * 0.5f, base_center.y, base_center.z - bd * 0.5f};
    out.bounds_max = {base_center.x + bw * 0.5f, base_center.y + bh, base_center.z + bd * 0.5f};
    out.impact_origin = custom_impact_offset
        ? (base_center + *custom_impact_offset)
        : Vec3f{base_center.x + bw * 0.28f, base_center.y + bh * 0.58f, base_center.z + bd * 0.44f};

    // Build structural slabs (hollow architectural walls + roof/floors for buildings, or 1 solid volume for PolyMesh!)
    std::vector<SlabDef> slabs;
    const bool is_wood = (mat == "wood");
    if (solid_mesh_mode) {
        const Vec3f wood_aniso = (bh >= bw && bh >= bd) ? Vec3f{7.5f, 1.0f, 7.5f} : Vec3f{1.0f, 7.5f, 7.5f};
        slabs.push_back({out.bounds_min, out.bounds_max, is_wood ? wood_aniso : Vec3f{1, 1, 1}, static_cast<int>(target_pieces)});
    } else {
        const float wt = std::clamp(std::min(bw, bd) * 0.08f, 0.35f, 0.75f);
        const float st = std::clamp(bh * 0.05f, 0.30f, 0.55f);
        const int per_wall = std::max(10, static_cast<int>(target_pieces) / 5);
        const int per_slab = std::max(6, static_cast<int>(target_pieces) / 8);

        // Front (+Z) & Back (-Z) walls
        slabs.push_back({{out.bounds_min.x, out.bounds_min.y, out.bounds_max.z - wt},
                         {out.bounds_max.x, out.bounds_max.y - st, out.bounds_max.z},
                         is_wood ? Vec3f{7.5f, 1.0f, 1.0f} : Vec3f{1, 1, 1}, per_wall});
        slabs.push_back({{out.bounds_min.x, out.bounds_min.y, out.bounds_min.z},
                         {out.bounds_max.x, out.bounds_max.y - st, out.bounds_min.z + wt},
                         is_wood ? Vec3f{7.5f, 1.0f, 1.0f} : Vec3f{1, 1, 1}, per_wall});
        // Right (+X) & Left (-X) walls
        slabs.push_back({{out.bounds_max.x - wt, out.bounds_min.y, out.bounds_min.z + wt},
                         {out.bounds_max.x, out.bounds_max.y - st, out.bounds_max.z - wt},
                         is_wood ? Vec3f{1.0f, 1.0f, 7.5f} : Vec3f{1, 1, 1}, per_wall});
        slabs.push_back({{out.bounds_min.x, out.bounds_min.y, out.bounds_min.z + wt},
                         {out.bounds_min.x + wt, out.bounds_max.y - st, out.bounds_max.z - wt},
                         is_wood ? Vec3f{1.0f, 1.0f, 7.5f} : Vec3f{1, 1, 1}, per_wall});
        // Roof slab
        slabs.push_back({{out.bounds_min.x, out.bounds_max.y - st, out.bounds_min.z},
                         {out.bounds_max.x, out.bounds_max.y, out.bounds_max.z},
                         is_wood ? Vec3f{1.0f, 1.0f, 7.5f} : Vec3f{1, 1, 1}, per_slab});
        // Mid-height interior floor slab (adds authentic exposed interior deck in collapsed ruins!)
        if (bh >= 6.5f) {
            const float fy = out.bounds_min.y + bh * 0.48f;
            slabs.push_back({{out.bounds_min.x + wt, fy - st * 0.45f, out.bounds_min.z + wt},
                             {out.bounds_max.x - wt, fy + st * 0.45f, out.bounds_max.z - wt},
                             is_wood ? Vec3f{1.0f, 1.0f, 7.5f} : Vec3f{1, 1, 1}, std::max(5, per_slab - 2)});
        }
    }

    // Fracture every slab using exact 3D Voronoi half-space clipping!
    uint32_t next_id = 0;
    for (std::size_t si = 0; si < slabs.size(); ++si) {
        const auto sites = generate_sites_for_slab(slabs[si], mat, out.impact_origin, seed, static_cast<uint32_t>(si + 1));
        auto cells = compute_voronoi_cells_for_slab(slabs[si].mn, slabs[si].mx, sites, slabs[si].aniso);
        for (auto& poly : cells) {
            Vec3f com{0, 0, 0}, he{0.2f, 0.2f, 0.2f};
            float vol = 0.0f;
            std::vector<Vec3f> hull;
            compute_poly_stats(poly, com, he, vol, hull);
            if (vol < 0.002f) continue;

            FracturePiece fp;
            fp.id = next_id++;
            fp.material = mat;
            fp.half_extents = he;
            fp.mass_kg = std::max(15.0f, vol * pal.density_kg_m3);
            fp.initial_pos = com;
            fp.final_pos = com;
            fp.is_static_anchor = ((com.y - he.y) <= (out.bounds_min.y + 0.45f));
            fp.convex_hull_points = std::move(hull);
            fp.cluster_id = static_cast<uint32_t>(si);
            fp.fracture_level = 1;
            fp.dynamic_release_frame = 0;

            build_piece_mesh_from_poly(poly, com, pal, eff_noise, do_rebar, seed, fp,
                                       out.interior_cut_tris, out.rebar_bars);
            if (fp.local_indices.empty()) continue;

            out.polys.push_back(std::move(poly));
            out.pieces.push_back(std::move(fp));
        }
    }

    // Build real Voronoi neighbor adjacency constraint graph (pieces whose AABBs touch within 0.22 m!)
    const std::size_t np = out.pieces.size();
    const float touch_pad = 0.22f;
    for (std::size_t i = 0; i < np; ++i) {
        const auto& a = out.pieces[i];
        for (std::size_t j = i + 1; j < np; ++j) {
            const auto& b = out.pieces[j];
            if (std::abs(a.initial_pos.x - b.initial_pos.x) <= (a.half_extents.x + b.half_extents.x + touch_pad) &&
                std::abs(a.initial_pos.y - b.initial_pos.y) <= (a.half_extents.y + b.half_extents.y + touch_pad) &&
                std::abs(a.initial_pos.z - b.initial_pos.z) <= (a.half_extents.z + b.half_extents.z + touch_pad)) {
                const float jitter = 0.78f + 0.44f * hash_unit_f32(seed, static_cast<uint32_t>(i * 131u + j), 9u);
                out.constraints.push_back({static_cast<uint32_t>(i), static_cast<uint32_t>(j),
                                           glue_strength_n * pal.glue_mult * jitter, false});
            }
        }
    }
    return out;
}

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
        out_n.push_back(normalize(rotate_euler_xyz(fp.local_normals[i], world_rot)));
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

} // namespace

void register_physics_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    // ========================================================================
    // 1. physics.material_fracture (Pure Exact 3D Voronoi & Material Fracture)
    // ========================================================================
    registry.register_op({
        "physics.material_fracture",
        "Physics",
        "Performs exact 3D Voronoi half-space material fracture (concrete+rebar, anisotropic wood splinters, radial spiderweb glass, running-bond brick) with 3D FBM interior cut relief on any PolyMesh or CityBuilding.",
        1,
        1,
        {
            {"seed", "Seed", "Fracture RNG seed", int64_t{7070}},
            {"building_index", "Building Index", "Target CityLayout building (-1 uses input PolyMesh)", int64_t{0}},
            {"use_input_mesh", "Fracture Input PolyMesh", "1 = fracture input PolyMesh volume directly, 0 = CityBuilding", int64_t{0}},
            {"material", "Material Pattern", "concrete, wood, glass, or brick", std::string("concrete")},
            {"piece_count", "Target Voronoi Pieces", "Approximate fractured shard count (12..240)", int64_t{72}},
            {"interior_noise_m", "Interior Cut Relief (m)", "3D FBM displacement on interior fracture planes (-1 = material default)", -1.0},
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
            const float noise_m = static_cast<float>(param_f64(node, "interior_noise_m", -1.0));
            const bool rebar = (param_i64(node, "rebar_enabled", 1) != 0);
            const float explode_m = static_cast<float>(std::clamp(param_f64(node, "explode_view_m", 0.0), 0.0, 20.0));

            auto asm_res = build_material_fracture_assembly(inputs, b_idx, use_mesh, mat, target_n,
                                                            noise_m, rebar, 45000.0f, seed);
            if (asm_res.pieces.empty()) {
                res.error = "physics.material_fracture produced zero valid Voronoi cells";
                return res;
            }

            const Vec3f cen = (asm_res.bounds_min + asm_res.bounds_max) * 0.5f;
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
        "Fractures a structure or arbitrary PolyMesh via exact 3D Voronoi Material Fracture (concrete+rebar, wood splinters, radial glass, brick) with interior noise relief, runs a 60Hz CyPhys RBD collapse with dynamic mid-sim impact re-fracture, and bakes ruins + frame cache.",
        1,
        1,
        {
            {"seed", "Seed", "Fracture & debris RNG seed", int64_t{5050}},
            {"building_index", "Target Building Index", "Building index from CityLayout (-1 uses standalone/mesh)", int64_t{0}},
            {"use_input_mesh", "Use Input PolyMesh", "1 = fracture input PolyMesh directly", int64_t{0}},
            {"subdiv_x", "Fracture Density X", "Controls target Voronoi piece count", int64_t{5}},
            {"subdiv_y", "Fracture Density Y", "Controls target Voronoi piece count", int64_t{5}},
            {"subdiv_z", "Fracture Density Z", "Controls target Voronoi piece count", int64_t{4}},
            {"blast_force", "Blast Impulse (N*s)", "Explosion / impact impulse magnitude", 180000.0},
            {"blast_radius_m", "Blast Radius (m)", "Damage radius around impact origin", 9.0},
            {"glue_strength_n", "Glue Strength (N)", "Breakable constraint threshold", 45000.0},
            {"sim_frames", "Simulation Frames", "Number of 60Hz RBD physics frames to simulate", int64_t{90}},
            {"material", "Material Pattern", "concrete, brick, wood, or glass", std::string("concrete")},
            {"interior_noise_m", "Interior Cut Relief (m)", "3D FBM displacement on interior cuts (-1 = material default)", -1.0},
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
            const float blast_force = static_cast<float>(std::max(0.0, param_f64(node, "blast_force", 180000.0)));
            const float blast_r = static_cast<float>(std::max(1.0, param_f64(node, "blast_radius_m", 9.0)));
            const float glue_str = static_cast<float>(std::max(100.0, param_f64(node, "glue_strength_n", 45000.0)));
            const uint32_t sim_frames = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_frames", 90), 1, 600));
            const std::string mat = param_str(node, "material", "concrete");
            const float noise_m = static_cast<float>(param_f64(node, "interior_noise_m", -1.0));
            const bool rebar = (param_i64(node, "rebar_enabled", 1) != 0);
            const bool dyn_refracture = (param_i64(node, "enable_impact_refracture", 1) != 0);
            const float refracture_dv = static_cast<float>(std::clamp(param_f64(node, "impact_refracture_dv", 2.8), 0.5, 40.0));

            const uint32_t target_pieces = std::clamp<uint32_t>(2u * (nx * ny + nz * ny) + nx * nz, 48u, 180u);
            auto asm_res = build_material_fracture_assembly(inputs, b_idx, use_mesh, mat, target_pieces,
                                                            noise_m, rebar, glue_str, seed);
            if (asm_res.pieces.empty()) {
                res.error = "physics.fracture_and_destroy produced zero fractured pieces";
                return res;
            }

            const MaterialPalette pal = get_material_palette(mat);
            const float eff_noise = (noise_m >= 0.0f) ? noise_m : pal.default_noise_m;
            const Vec3f bsz = asm_res.bounds_max - asm_res.bounds_min;
            const float diag = len3(bsz);
            const float eff_blast_r = std::max(blast_r, diag * 0.85f);
            const Vec3f blast_origin = asm_res.impact_origin;
            const float ground_y = asm_res.bounds_min.y;

            auto scene = std::make_shared<DestructionScene>();
            scene->sim_frames = sim_frames;
            scene->dt = 1.0f / 60.0f;
            scene->fracture_pattern = asm_res.pattern_name;
            scene->interior_cut_triangles = asm_res.interior_cut_tris;
            scene->rebar_bar_count = asm_res.rebar_bars;
            scene->pieces = std::move(asm_res.pieces);
            scene->constraints = std::move(asm_res.constraints);
            std::vector<ConvexPoly3D> piece_polys = std::move(asm_res.polys);

            std::size_t n_pieces = scene->pieces.size();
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
                        for (int k = 0; k < 2; ++k) {
                            const uint32_t dsalt = c.piece_a * 97u + c.piece_b * 13u + static_cast<uint32_t>(k);
                            scene->debris_positions.push_back({
                                mid.x + (hash_unit_f32(seed, dsalt, 1u) - 0.5f) * 1.5f,
                                ground_y + 0.10f,
                                mid.z + (hash_unit_f32(seed, dsalt, 2u) - 0.5f) * 1.5f,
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

            // Guarantee dynamic blast release on upper non-anchor chunks near blast if glue was super tight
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

            // Per-piece frame trajectory buffer (supports dynamic mid-sim Level-2 shard spawning cleanly!)
            std::vector<std::vector<SimFrameTransform>> traj(n_pieces);
            for (std::size_t i = 0; i < n_pieces; ++i) traj[i].reserve(sim_frames);
            const float dt = scene->dt;
            const std::size_t kMaxDynamicSplits = 18;
            std::size_t splits_done = 0;

#ifdef SEEDXEL_HAS_CYPHYS
            {
                auto to_cy_pos = [](const Vec3f& p) -> cyskalyr::DVec3 {
                    return {static_cast<double>(p.x) * 100.0, static_cast<double>(p.z) * 100.0, static_cast<double>(p.y) * 100.0};
                };
                auto from_cy_pos = [](const cyskalyr::DVec3& p) -> Vec3f {
                    return {static_cast<float>(p.x * 0.01), static_cast<float>(p.z * 0.01), static_cast<float>(p.y * 0.01)};
                };
                auto to_cy_vec = [](const Vec3f& v) -> cyskalyr::Vec3 {
                    return {v.x * 100.0f, v.z * 100.0f, v.y * 100.0f};
                };
                auto from_cy_vec = [](const cyskalyr::Vec3& v) -> Vec3f {
                    return {v.x * 0.01f, v.z * 0.01f, v.y * 0.01f};
                };
                auto quat_to_euler_sx = [](const cyskalyr::Quat& q) -> Vec3f {
                    const float sinr_cosp = 2.0f * (q.w * q.x + q.y * q.z);
                    const float cosr_cosp = 1.0f - 2.0f * (q.x * q.x + q.y * q.y);
                    const float rx = std::atan2(sinr_cosp, cosr_cosp);
                    const float sinp = std::clamp(2.0f * (q.w * q.y - q.z * q.x), -1.0f, 1.0f);
                    const float rz = std::asin(sinp);
                    const float siny_cosp = 2.0f * (q.w * q.z + q.x * q.y);
                    const float cosy_cosp = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
                    const float ry = std::atan2(siny_cosp, cosy_cosp);
                    return {rx, ry, rz};
                };

                cyphys::PhysicsWorldConfig pcfg;
                pcfg.workerThreads = 1;
                cyphys::PhysicsWorld world(pcfg);

                cyphys::BodyDesc gdesc;
                gdesc.motionType = cyphys::MotionType::Static;
                gdesc.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{50000.0f, 50000.0f, 500.0f});
                gdesc.transform = cyskalyr::WorldRigidTransform(
                    to_cy_pos({(asm_res.bounds_min.x + asm_res.bounds_max.x) * 0.5f, ground_y - 5.0f,
                               (asm_res.bounds_min.z + asm_res.bounds_max.z) * 0.5f}),
                    cyskalyr::Quat::identity());
                gdesc.material.friction = 0.78f;
                gdesc.material.restitution = 0.14f;
                (void)world.createBody(gdesc);

                std::vector<cyphys::BodyId> body_ids(n_pieces);
                for (std::size_t i = 0; i < n_pieces; ++i) {
                    cyphys::BodyDesc bd;
                    bd.motionType = supported[i] ? cyphys::MotionType::Static : cyphys::MotionType::Dynamic;
                    bd.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{
                        std::max(8.0f, scene->pieces[i].half_extents.x * 100.0f),
                        std::max(8.0f, scene->pieces[i].half_extents.z * 100.0f),
                        std::max(8.0f, scene->pieces[i].half_extents.y * 100.0f),
                    });
                    bd.transform = cyskalyr::WorldRigidTransform(to_cy_pos(pos[i]), cyskalyr::Quat::identity());
                    bd.massOverride = scene->pieces[i].mass_kg;
                    bd.linearVelocity = supported[i] ? cyskalyr::Vec3::zero() : to_cy_vec(vel[i]);
                    bd.angularVelocity = supported[i] ? cyskalyr::Vec3::zero() : cyskalyr::Vec3{ang_vel[i].x, ang_vel[i].z, ang_vel[i].y};
                    bd.material.friction = 0.68f;
                    bd.material.restitution = 0.16f;
                    bd.linearDamping = 0.04f;
                    bd.angularDamping = 0.08f;
                    body_ids[i] = world.createBody(bd);
                }

                // 3. Step 60Hz CyPhys World + Dynamic Level-2 Impact Re-Fracture!
                for (uint32_t f = 0; f < sim_frames; ++f) {
                    world.step(dt);
                    const std::size_t cur_n = scene->pieces.size();
                    std::vector<std::size_t> to_split;

                    for (std::size_t i = 0; i < cur_n; ++i) {
                        if (!supported[i]) {
                            const auto tf = world.getBodyTransform(body_ids[i]);
                            pos[i] = from_cy_pos(tf.translation);
                            rot[i] = quat_to_euler_sx(tf.rotation);
                            vel[i] = from_cy_vec(world.getBodyLinearVelocity(body_ids[i]));

                            // Detect sharp impact shock (ground slam or slab-on-slab collision!)
                            const float shock_dv = len3(vel[i] - prev_vel[i]);
                            if (dyn_refracture && f >= 4u && splits_done + to_split.size() < kMaxDynamicSplits &&
                                scene->pieces[i].fracture_level == 1u && scene->pieces[i].mass_kg > 40.0f &&
                                shock_dv >= refracture_dv && i < piece_polys.size() && !piece_polys[i].empty()) {
                                to_split.push_back(i);
                            }
                            prev_vel[i] = vel[i];
                        }
                        traj[i].push_back({pos[i], rot[i]});
                    }

                    // Execute genuine 3D Voronoi half-space mid-simulation splitting on impacted chunks!
                    for (std::size_t pi : to_split) {
                        const uint32_t sp_salt = static_cast<uint32_t>(pi * 313u + f * 17u);
                        const Vec3f cut_n = normalize({
                            hash_unit_f32(seed, sp_salt, 1u) - 0.5f,
                            (hash_unit_f32(seed, sp_salt, 2u) - 0.5f) * 0.6f,
                            hash_unit_f32(seed, sp_salt, 3u) - 0.5f,
                        });
                        const Vec3f cut_pt = scene->pieces[pi].initial_pos;
                        ConvexPoly3D poly_a = piece_polys[pi];
                        ConvexPoly3D poly_b = piece_polys[pi];
                        clip_polyhedron_halfspace(poly_a, cut_pt, cut_n);
                        clip_polyhedron_halfspace(poly_b, cut_pt, cut_n * -1.0f);
                        if (poly_a.empty() || poly_b.empty()) continue;

                        Vec3f com_a, he_a, com_b, he_b;
                        float vol_a = 0.0f, vol_b = 0.0f;
                        std::vector<Vec3f> hull_a, hull_b;
                        compute_poly_stats(poly_a, com_a, he_a, vol_a, hull_a);
                        compute_poly_stats(poly_b, com_b, he_b, vol_b, hull_b);
                        if (vol_a < 0.002f || vol_b < 0.002f) continue;

                        // Update parent chunk to Level-2 half A
                        scene->pieces[pi].fracture_level = 2;
                        scene->pieces[pi].half_extents = he_a;
                        scene->pieces[pi].mass_kg = std::max(12.0f, vol_a * pal.density_kg_m3);
                        scene->pieces[pi].convex_hull_points = std::move(hull_a);
                        build_piece_mesh_from_poly(poly_a, com_a, pal, eff_noise, false, seed + f,
                                                   scene->pieces[pi], scene->interior_cut_triangles, scene->rebar_bar_count);
                        piece_polys[pi] = std::move(poly_a);

                        // Spawn dynamic Level-2 half B as a brand-new CyPhys rigid body at frame f!
                        FracturePiece child;
                        child.id = static_cast<uint32_t>(scene->pieces.size());
                        child.material = mat;
                        child.half_extents = he_b;
                        child.mass_kg = std::max(12.0f, vol_b * pal.density_kg_m3);
                        child.is_static_anchor = false;
                        child.initial_pos = com_b;
                        child.final_pos = pos[pi] + cut_n * 0.22f;
                        child.convex_hull_points = std::move(hull_b);
                        child.cluster_id = scene->pieces[pi].cluster_id;
                        child.fracture_level = 2;
                        child.dynamic_release_frame = static_cast<int32_t>(f);
                        build_piece_mesh_from_poly(poly_b, com_b, pal, eff_noise, false, seed + f + 7u,
                                                   child, scene->interior_cut_triangles, scene->rebar_bar_count);

                        const Vec3f c_pos = pos[pi] + rotate_euler_xyz(com_b - com_a, rot[pi]) * 0.65f + Vec3f{0.0f, 0.14f, 0.0f};
                        const Vec3f c_vel = vel[pi] + cut_n * 2.4f + Vec3f{0.0f, 1.3f, 0.0f};
                        const Vec3f c_ang{(hash_unit_f32(seed, sp_salt, 5u) - 0.5f) * 6.0f,
                                          (hash_unit_f32(seed, sp_salt, 6u) - 0.5f) * 6.0f,
                                          (hash_unit_f32(seed, sp_salt, 7u) - 0.5f) * 6.0f};

                        cyphys::BodyDesc cbd;
                        cbd.motionType = cyphys::MotionType::Dynamic;
                        cbd.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{
                            std::max(6.0f, he_b.x * 100.0f),
                            std::max(6.0f, he_b.z * 100.0f),
                            std::max(6.0f, he_b.y * 100.0f),
                        });
                        cbd.transform = cyskalyr::WorldRigidTransform(to_cy_pos(c_pos), cyskalyr::Quat::identity());
                        cbd.massOverride = child.mass_kg;
                        cbd.linearVelocity = to_cy_vec(c_vel);
                        cbd.angularVelocity = cyskalyr::Vec3{c_ang.x, c_ang.z, c_ang.y};
                        cbd.material.friction = 0.68f;
                        cbd.material.restitution = 0.18f;
                        cbd.linearDamping = 0.05f;
                        cbd.angularDamping = 0.09f;

                        body_ids.push_back(world.createBody(cbd));
                        piece_polys.push_back(std::move(poly_b));
                        scene->pieces.push_back(std::move(child));
                        supported.push_back(0u);
                        pos.push_back(c_pos);
                        rot.push_back(rot[pi]);
                        vel.push_back(c_vel);
                        prev_vel.push_back(c_vel);
                        ang_vel.push_back(c_ang);
                        // Seamless trajectory backfill from parent for frames 0..f-1 + live position at frame f!
                        std::vector<SimFrameTransform> child_traj = traj[pi];
                        child_traj.back() = {c_pos, rot[pi]};
                        traj.push_back(std::move(child_traj));

                        // Emit fresh micro-rubble impact dust/shards at collision point!
                        for (int k = 0; k < 4; ++k) {
                            scene->debris_positions.push_back({
                                pos[pi].x + (hash_unit_f32(seed, sp_salt + static_cast<uint32_t>(k), 11u) - 0.5f) * 1.4f,
                                ground_y + 0.08f,
                                pos[pi].z + (hash_unit_f32(seed, sp_salt + static_cast<uint32_t>(k), 12u) - 0.5f) * 1.4f,
                            });
                        }
                        ++splits_done;
                        ++scene->impact_refracture_events;
                    }
                }
                scene->used_cyphys = true;
            }
#else
            for (uint32_t f = 0; f < sim_frames; ++f) {
                for (std::size_t i = 0; i < scene->pieces.size(); ++i) {
                    if (!supported[i]) {
                        vel[i].y -= 9.81f * dt;
                        pos[i] = pos[i] + vel[i] * dt;
                        rot[i] = rot[i] + ang_vel[i] * dt;
                        const float min_y = ground_y + scene->pieces[i].half_extents.y * 0.75f;
                        if (pos[i].y < min_y) {
                            pos[i].y = min_y;
                            if (vel[i].y < 0.0f) vel[i].y = -vel[i].y * 0.22f;
                            vel[i].x *= 0.72f; vel[i].z *= 0.72f;
                            ang_vel[i] = ang_vel[i] * 0.65f;
                        }
                    }
                    traj[i].push_back({pos[i], rot[i]});
                }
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
    // 4. physics.drop_to_ground (Physically settle scattered props via CyPhys)
    // ========================================================================
    registry.register_op({
        "physics.drop_to_ground",
        "Physics",
        "Drops scattered points/props from drop_height_m and settles them physically onto the terrain using Cyphys rigid-body collisions.",
        1,
        1,
        {
            {"drop_height_m", "Drop Height (m)", "Initial lift above terrain before physical drop", 3.5},
            {"sim_steps", "Sim Steps (60 Hz)", "Physics integration steps for settling", int64_t{60}},
            {"prop_radius_m", "Prop Radius (m)", "Collision radius for each settled object", 0.45},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].points || inputs[0].points->count() == 0) {
                res.error = "physics.drop_to_ground requires a non-empty PointCloud on input 0";
                return res;
            }
            const auto& in_pts = *inputs[0].points;
            const float lift = static_cast<float>(std::clamp(param_f64(node, "drop_height_m", 3.5), 0.1, 50.0));
            const uint32_t steps = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_steps", 60), 10, 300));
            const float rad = static_cast<float>(std::clamp(param_f64(node, "prop_radius_m", 0.45), 0.05, 5.0));

            FloatColumnPtr hcol;
            const Heightfield* hf = inputs[0].heightfield.get();
            if (hf && !hf->empty()) {
                hcol = resolve_heightfield_cpu(*hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            }
            auto sample_ground = [&](float wx, float wz) -> float {
                if (!hf || !hcol) return 0.0f;
                const uint32_t gx = static_cast<uint32_t>(std::clamp(wx / hf->world_size_x, 0.0f, 1.0f) * static_cast<float>(hf->width - 1u));
                const uint32_t gy = static_cast<uint32_t>(std::clamp(wz / hf->world_size_z, 0.0f, 1.0f) * static_cast<float>(hf->height - 1u));
                return (*hcol)[static_cast<std::size_t>(gy) * hf->width + gx];
            };

            auto out_pos = std::make_shared<std::vector<Vec3f>>(*in_pts.positions);
            const std::size_t sim_n = std::min<std::size_t>(out_pos->size(), 256u);
            bool used_cyphys = false;

#ifdef SEEDXEL_HAS_CYPHYS
            {
                cyphys::PhysicsWorldConfig pcfg;
                pcfg.workerThreads = 1;
                cyphys::PhysicsWorld world(pcfg);
                std::vector<cyphys::BodyId> bodies(sim_n);
                std::vector<float> ground_ys(sim_n);
                for (std::size_t i = 0; i < sim_n; ++i) {
                    const Vec3f& p = (*out_pos)[i];
                    const float gy = sample_ground(p.x, p.z);
                    ground_ys[i] = gy;
                    cyphys::BodyDesc gdesc;
                    gdesc.motionType = cyphys::MotionType::Static;
                    gdesc.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{400.0f, 400.0f, 50.0f});
                    gdesc.transform = cyskalyr::WorldRigidTransform(
                        {static_cast<double>(p.x) * 100.0, static_cast<double>(p.z) * 100.0, static_cast<double>(gy - 0.5f) * 100.0},
                        cyskalyr::Quat::identity());
                    (void)world.createBody(gdesc);

                    cyphys::BodyDesc bdesc;
                    bdesc.motionType = cyphys::MotionType::Dynamic;
                    bdesc.shape = std::make_shared<cyphys::SphereShape>(rad * 100.0f);
                    bdesc.transform = cyskalyr::WorldRigidTransform(
                        {static_cast<double>(p.x) * 100.0, static_cast<double>(p.z) * 100.0, static_cast<double>(gy + lift) * 100.0},
                        cyskalyr::Quat::identity());
                    bdesc.massOverride = 35.0f;
                    bdesc.material.friction = 0.8f;
                    bdesc.material.restitution = 0.1f;
                    bodies[i] = world.createBody(bdesc);
                }
                for (uint32_t s = 0; s < steps; ++s) world.step(1.0f / 60.0f);
                for (std::size_t i = 0; i < sim_n; ++i) {
                    const auto tf = world.getBodyTransform(bodies[i]);
                    (*out_pos)[i] = {static_cast<float>(tf.translation.x * 0.01),
                                     std::max(ground_ys[i], static_cast<float>(tf.translation.z * 0.01) - rad),
                                     static_cast<float>(tf.translation.y * 0.01)};
                }
                used_cyphys = true;
            }
#else
            for (std::size_t i = 0; i < sim_n; ++i) {
                (*out_pos)[i].y = sample_ground((*out_pos)[i].x, (*out_pos)[i].z);
            }
#endif

            auto pts = std::make_shared<PointCloud>(in_pts);
            pts->positions = out_pos;
            res.output = inputs[0];
            res.output.points = std::move(pts);
            res.output.metadata["physics_settled_points"] = std::to_string(sim_n);
            res.output.metadata["used_cyphys"] = used_cyphys ? "true" : "false";
            res.output.metadata["drop_to_ground_cyphys"] = used_cyphys ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
