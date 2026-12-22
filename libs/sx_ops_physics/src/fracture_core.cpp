#include "fracture_core.hpp"

#include "sx/core/hash.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace sx::ops::detail {

// ============================================================================
// Coherent 3D Value Noise FBM (used for jagged interior fracture cut relief!)
// ============================================================================
static float hash3_f32(int ix, int iy, int iz, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u ^
                 static_cast<uint32_t>(iy) * 668265263u ^
                 static_cast<uint32_t>(iz) * 2147483647u ^
                 (seed * 1597334677u);
    h = (h ^ (h >> 13)) * 1274126177u;
    return static_cast<float>((h ^ (h >> 16)) & 0x00FFFFFFu) / 16777215.0f;
}

static float value_noise3(const Vec3f& p, uint32_t seed) {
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

static float fbm3(const Vec3f& p, uint32_t seed) {
    return 0.57f * value_noise3(p, seed) +
           0.29f * value_noise3(p * 2.13f, seed + 17u) +
           0.14f * value_noise3(p * 4.41f, seed + 53u);
}

// ============================================================================
// Exact 3D Convex Polyhedron Half-Space Clipper (Sutherland-Hodgman 3D!)
// ============================================================================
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
void clip_polyhedron_halfspace(ConvexPoly3D& poly, const Vec3f& plane_pt, const Vec3f& plane_nrm_in, float eps) {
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

static void scale_polyhedron(ConvexPoly3D& poly, const Vec3f& s) {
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

static float poly_max_dist_to(const ConvexPoly3D& poly, const Vec3f& pt) {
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

static void append_local_box_colored(FracturePiece& fp,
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
// Removes every site closer than min_sep to a site kept before it (stable, order-preserving).
static void dedupe_sites(std::vector<Vec3f>& sites, float min_sep) {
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

} // namespace sx::ops::detail
