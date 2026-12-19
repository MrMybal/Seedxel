#include "sx/ops/city_ops.hpp"
#include "sx/io/exchange.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sx::ops {

void register_nav_operators(graph::OperatorRegistry& reg);
void register_micro_detail_operators(graph::OperatorRegistry& reg);

namespace {

constexpr float kPi = 3.14159265358979323846f;

// Yaw convention used by every city operator (reference: BuildingSpec::local_to_world):
//   local +X -> world ( cos(yaw), +sin(yaw)) in XZ
//   local +Z -> world (-sin(yaw),  cos(yaw)) in XZ   (the "front"/outward direction of a piece)
// Nominal facade bay width of polygonal (wall-to-wall) buildings.
constexpr float kFacadeBayM = 4.0f;
// Minimum clear gap kept between two building footprints.
constexpr float kBuildingGapM = 0.75f;
// InstancePrototype::stratum of modular kit pieces (0 = canopy, 1 = shrub, 2 = ground/rock are foliage strata).
constexpr uint32_t kModularPieceStratum = 3u;

float sample_hf(const Heightfield& hf, const std::vector<float>& data, float wx, float wz) {
    if (hf.width == 0u || hf.height == 0u || !std::isfinite(wx) || !std::isfinite(wz)) return 0.0f;
    const float u = std::clamp(wx / std::max(1e-4f, hf.world_size_x), 0.0f, 1.0f);
    const float v = std::clamp(wz / std::max(1e-4f, hf.world_size_z), 0.0f, 1.0f);
    const uint32_t gx = std::min(static_cast<uint32_t>(u * static_cast<float>(hf.width - 1u)), hf.width - 1u);
    const uint32_t gy = std::min(static_cast<uint32_t>(v * static_cast<float>(hf.height - 1u)), hf.height - 1u);
    const std::size_t idx = static_cast<std::size_t>(gy) * hf.width + gx;
    return idx < data.size() ? data[idx] : 0.0f;
}

// Bilinear sample (used for mask clearance tests, where the cell-truncating sample_hf is too coarse).
float sample_hf_bilinear(const Heightfield& hf, const std::vector<float>& data, float wx, float wz) {
    if (hf.width == 0u || hf.height == 0u || !std::isfinite(wx) || !std::isfinite(wz)) return 0.0f;
    if (data.size() < static_cast<std::size_t>(hf.width) * hf.height) return 0.0f;
    const float u = std::clamp(wx / std::max(1e-4f, hf.world_size_x), 0.0f, 1.0f) * static_cast<float>(hf.width - 1u);
    const float v = std::clamp(wz / std::max(1e-4f, hf.world_size_z), 0.0f, 1.0f) * static_cast<float>(hf.height - 1u);
    const uint32_t x0 = std::min(static_cast<uint32_t>(u), hf.width - 1u);
    const uint32_t z0 = std::min(static_cast<uint32_t>(v), hf.height - 1u);
    const uint32_t x1 = std::min(x0 + 1u, hf.width - 1u);
    const uint32_t z1 = std::min(z0 + 1u, hf.height - 1u);
    const float fx = u - static_cast<float>(x0);
    const float fz = v - static_cast<float>(z0);
    const std::size_t w = hf.width;
    const float a = data[static_cast<std::size_t>(z0) * w + x0];
    const float b = data[static_cast<std::size_t>(z0) * w + x1];
    const float c = data[static_cast<std::size_t>(z1) * w + x0];
    const float d = data[static_cast<std::size_t>(z1) * w + x1];
    return (a * (1.0f - fx) + b * fx) * (1.0f - fz) + (c * (1.0f - fx) + d * fx) * fz;
}

// 2D Point-in-Polygon (ray-casting in XZ plane)
bool point_in_poly_xz(float px, float pz, const std::vector<Vec3f>& poly) {
    bool inside = false;
    const std::size_t n = poly.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const float xi = poly[i].x, zi = poly[i].z;
        const float xj = poly[j].x, zj = poly[j].z;
        const bool intersect = ((zi > pz) != (zj > pz)) &&
                               (px < (xj - xi) * (pz - zi) / ((zj - zi) + 1e-9f) + xi);
        if (intersect) inside = !inside;
    }
    return inside;
}

float signed_area_xz(const std::vector<Vec3f>& poly) {
    double a = 0.0;
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& p0 = poly[i];
        const auto& p1 = poly[(i + 1) % n];
        a += static_cast<double>(p0.x) * p1.z - static_cast<double>(p1.x) * p0.z;
    }
    return static_cast<float>(a * 0.5);
}

// Minimum distance in XZ from a point to the boundary of a polygon.
float dist_to_poly_boundary_xz(float px, float pz, const std::vector<Vec3f>& poly) {
    float best = std::numeric_limits<float>::max();
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& a = poly[i];
        const Vec3f& b = poly[(i + 1) % n];
        const float ex = b.x - a.x, ez = b.z - a.z;
        const float el2 = ex * ex + ez * ez;
        const float t = (el2 > 1e-8f) ? std::clamp(((px - a.x) * ex + (pz - a.z) * ez) / el2, 0.0f, 1.0f) : 0.0f;
        const float dx = px - (a.x + ex * t), dz = pz - (a.z + ez * t);
        best = std::min(best, std::sqrt(dx * dx + dz * dz));
    }
    return best;
}

// Separating-axis test using the edge normals of polygon a (exact for convex polygons, conservative otherwise).
bool has_separating_axis_xz(const std::vector<Vec3f>& a, const std::vector<Vec3f>& b, float margin) {
    const std::size_t n = a.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& p0 = a[i];
        const Vec3f& p1 = a[(i + 1) % n];
        const float ex = p1.x - p0.x, ez = p1.z - p0.z;
        const float el = std::sqrt(ex * ex + ez * ez);
        if (el < 1e-5f) continue;
        const float nx = ez / el, nz = -ex / el;
        float min_a = std::numeric_limits<float>::max(), max_a = std::numeric_limits<float>::lowest();
        float min_b = std::numeric_limits<float>::max(), max_b = std::numeric_limits<float>::lowest();
        for (const auto& p : a) {
            const float d = p.x * nx + p.z * nz;
            min_a = std::min(min_a, d);
            max_a = std::max(max_a, d);
        }
        for (const auto& p : b) {
            const float d = p.x * nx + p.z * nz;
            min_b = std::min(min_b, d);
            max_b = std::max(max_b, d);
        }
        if (max_a + margin < min_b || max_b + margin < min_a) return true;
    }
    return false;
}

// True when two footprints overlap or come closer than `margin` (never reports a false "separated").
bool polys_overlap_xz(const std::vector<Vec3f>& a, const std::vector<Vec3f>& b, float margin) {
    if (a.size() < 3 || b.size() < 3) return false;
    return !has_separating_axis_xz(a, b, margin) && !has_separating_axis_xz(b, a, margin);
}

// Local-frame extent of everything a building occupies on the ground (main mass + L/U wings emitted by city.to_mesh).
void building_local_bounds(const BuildingSpec& b, float& x0, float& x1, float& z0, float& z1) {
    b.local_footprint_bounds(x0, x1, z0, z1);
}

// World-space CCW footprint used for overlap tests: the exact polygon when present, the oriented rectangle otherwise.
std::vector<Vec3f> building_footprint_xz(const BuildingSpec& b) {
    if (b.shape == BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 3) return b.footprint_polygon;
    float x0 = 0.0f, x1 = 0.0f, z0 = 0.0f, z1 = 0.0f;
    building_local_bounds(b, x0, x1, z0, z1);
    return {
        b.local_to_world({x0, 0.0f, z0}),
        b.local_to_world({x1, 0.0f, z0}),
        b.local_to_world({x1, 0.0f, z1}),
        b.local_to_world({x0, 0.0f, z1}),
    };
}

// Facade bay (0..bays-1) of the edge p0->p1 that is closest to the building entrance.
int facade_door_bay(const Vec3f& p0, const Vec3f& p1, const Vec3f& entrance, int bays) {
    const float ex = p1.x - p0.x, ez = p1.z - p0.z;
    const float el2 = ex * ex + ez * ez;
    if (bays <= 1 || el2 < 1e-6f) return 0;
    const float t = std::clamp(((entrance.x - p0.x) * ex + (entrance.z - p0.z) * ez) / el2, 0.0f, 1.0f);
    return std::min(bays - 1, static_cast<int>(t * static_cast<float>(bays)));
}

// Straight-skeleton inward mitered offset polygon (CCW in XZ, clamped miter limit for chamfered corners).
// in_dist[i] is the inset distance of edge i (in_poly[i] -> in_poly[i + 1]); the result follows the CCW ring.
std::vector<Vec3f> inset_polygon_per_edge(const std::vector<Vec3f>& in_poly, const std::vector<float>& in_dist) {
    const std::size_t n = in_poly.size();
    if (n < 3 || in_dist.size() != n) return {};
    std::vector<Vec3f> poly = in_poly;
    std::vector<float> dist = in_dist;
    if (signed_area_xz(poly) < 0.0f) {
        std::reverse(poly.begin(), poly.end());
        // Edge i of the reversed ring is the original edge (n - 2 - i) walked backwards.
        for (std::size_t i = 0; i < n; ++i) dist[i] = in_dist[(2 * n - 2 - i) % n];
    }
    for (const float d : dist) {
        if (!(d > 0.0f)) return {};
    }

    struct Line2D { float ax, az, dx, dz, nx, nz; };
    std::vector<Line2D> lines(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& p0 = poly[i];
        const Vec3f& p1 = poly[(i + 1) % n];
        const float ex = p1.x - p0.x, ez = p1.z - p0.z;
        const float el = std::sqrt(ex * ex + ez * ez);
        if (el < 1e-4f) return {};
        const float tx = ex / el, tz = ez / el;
        // For CCW polygon in XZ (signed_area > 0), inward normal is (-tz, tx)
        const float nx = -tz, nz = tx;
        lines[i] = {p0.x + nx * dist[i], p0.z + nz * dist[i], tx, tz, nx, nz};
    }

    std::vector<Vec3f> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Line2D& l0 = lines[(i + n - 1) % n];
        const Line2D& l1 = lines[i];
        const float inset_d = std::max(dist[(i + n - 1) % n], dist[i]);
        const float max_miter = inset_d * 2.15f;
        const float det = l0.dx * l1.dz - l0.dz * l1.dx;
        float vx = poly[i].x, vz = poly[i].z;
        if (std::abs(det) > 1e-3f) {
            const float rhs_x = l1.ax - l0.ax;
            const float rhs_z = l1.az - l0.az;
            const float t = (rhs_x * l1.dz - rhs_z * l1.dx) / det;
            vx = l0.ax + l0.dx * t;
            vz = l0.az + l0.dz * t;
        } else {
            const float mx = (l0.nx + l1.nx) * 0.5f;
            const float mz = (l0.nz + l1.nz) * 0.5f;
            const float ml = std::max(1e-4f, std::sqrt(mx * mx + mz * mz));
            vx = poly[i].x + (mx / ml) * inset_d;
            vz = poly[i].z + (mz / ml) * inset_d;
        }
        // Clamp miter spikes on acute corners
        const float ox = vx - poly[i].x, oz = vz - poly[i].z;
        const float od = std::sqrt(ox * ox + oz * oz);
        if (od > max_miter) {
            vx = poly[i].x + ox * (max_miter / od);
            vz = poly[i].z + oz * (max_miter / od);
        }
        out.push_back({vx, poly[i].y, vz});
    }

    // Reject self-intersecting / inverted / collapsed insets
    if (signed_area_xz(out) < 20.0f) return {};
    for (std::size_t i = 0; i < n; ++i) {
        if (!point_in_poly_xz(out[i].x, out[i].z, poly)) return {};
        // Verify edge direction did not flip relative to original edge (prevents bowties!)
        const float ox0 = poly[(i + 1) % n].x - poly[i].x;
        const float oz0 = poly[(i + 1) % n].z - poly[i].z;
        const float nx0 = out[(i + 1) % n].x - out[i].x;
        const float nz0 = out[(i + 1) % n].z - out[i].z;
        if (ox0 * nx0 + oz0 * nz0 <= 1.0f) return {};
    }
    return out;
}

// Uniform-distance variant of inset_polygon_per_edge.
std::vector<Vec3f> inset_polygon_straight_skeleton(const std::vector<Vec3f>& in_poly, float inset_d) {
    if (in_poly.size() < 3 || inset_d <= 0.0f) return {};
    return inset_polygon_per_edge(in_poly, std::vector<float>(in_poly.size(), inset_d));
}

// Sutherland-Hodgman 2D polygon clipper in XZ (clips subject polygon against CCW convex clip polygon).
std::vector<Vec3f> clip_poly_to_convex_xz(const std::vector<Vec3f>& subject, const std::vector<Vec3f>& clip_ccw) {
    if (subject.size() < 3 || clip_ccw.size() < 3) return subject;
    std::vector<Vec3f> output = subject;
    const std::size_t cn = clip_ccw.size();
    for (std::size_t i = 0; i < cn && !output.empty(); ++i) {
        const Vec3f& cp1 = clip_ccw[i];
        const Vec3f& cp2 = clip_ccw[(i + 1) % cn];
        const float ex = cp2.x - cp1.x, ez = cp2.z - cp1.z;
        auto is_inside = [&](const Vec3f& p) {
            return (ex * (p.z - cp1.z) - ez * (p.x - cp1.x)) >= -1e-4f;
        };
        auto intersect = [&](const Vec3f& s, const Vec3f& e) -> Vec3f {
            const float dx = e.x - s.x, dz = e.z - s.z;
            const float denom = ex * dz - ez * dx;
            if (std::abs(denom) < 1e-6f) return s;
            const float t = (ex * (cp1.z - s.z) - ez * (cp1.x - s.x)) / denom;
            return {s.x + dx * t, s.y + (e.y - s.y) * t, s.z + dz * t};
        };
        std::vector<Vec3f> input = std::move(output);
        output.clear();
        Vec3f s = input.back();
        for (const Vec3f& e : input) {
            if (is_inside(e)) {
                if (!is_inside(s)) output.push_back(intersect(s, e));
                output.push_back(e);
            } else if (is_inside(s)) {
                output.push_back(intersect(s, e));
            }
            s = e;
        }
    }
    return output;
}

// Makes the rectangular BSP proxy of a polygonal (wall-to-wall) building consistent with its real footprint:
//   - the entrance is moved in front of the facade bay that city.to_mesh pierces as the door (edge 0 = street edge),
//   - every room gets its outline clipped to the footprint (world XZ, Y = floor elevation),
//   - interior pieces and furniture that fall outside the footprint are dropped.
void fit_interior_to_polygon(BuildingSpec& b) {
    const std::vector<Vec3f>& poly = b.footprint_polygon;
    if (poly.size() < 3) return;

    {
        const Vec3f& p0 = poly[0];
        const Vec3f& p1 = poly[1];
        const float ex = p1.x - p0.x, ez = p1.z - p0.z;
        const float el = std::sqrt(ex * ex + ez * ez);
        if (el > 1e-3f) {
            const int bays = std::max(1, static_cast<int>(std::round(el / kFacadeBayM)));
            const int door_bay = facade_door_bay(p0, p1, b.entrance_world_pos, bays);
            const float t = (static_cast<float>(door_bay) + 0.5f) / static_cast<float>(bays);
            // Outward normal of a CCW ring edge is (ez, -ex)
            float out_x = ez / el, out_z = -ex / el;
            if (signed_area_xz(poly) < 0.0f) {
                out_x = -out_x;
                out_z = -out_z;
            }
            b.entrance_world_pos = {p0.x + ex * t + out_x * 0.4f, b.center.y, p0.z + ez * t + out_z * 0.4f};
        }
    }

    std::vector<Vec3f> clip_ring = poly;
    if (signed_area_xz(clip_ring) < 0.0f) std::reverse(clip_ring.begin(), clip_ring.end());

    for (auto& fp : b.floorplans) {
        const float local_y = static_cast<float>(fp.floor_index) * b.floor_height_m;
        for (auto& rm : fp.rooms) {
            std::vector<Vec3f> r_quad = {
                b.local_to_world({rm.min_x, local_y, rm.min_z}),
                b.local_to_world({rm.max_x, local_y, rm.min_z}),
                b.local_to_world({rm.max_x, local_y, rm.max_z}),
                b.local_to_world({rm.min_x, local_y, rm.max_z}),
            };
            if (signed_area_xz(r_quad) < 0.0f) std::reverse(r_quad.begin(), r_quad.end());
            auto clipped = clip_poly_to_convex_xz(r_quad, clip_ring);
            for (auto& cv : clipped) cv.y = fp.elevation_y;
            for (auto& rv : r_quad) rv.y = fp.elevation_y;
            rm.polygon = clipped.size() >= 3 ? std::move(clipped) : std::move(r_quad);

            auto& furn = rm.furniture;
            furn.erase(std::remove_if(furn.begin(), furn.end(),
                                      [&](const InteriorFurniture& f) {
                                          const Vec3f wp = b.local_to_world(f.local_pos);
                                          return !point_in_poly_xz(wp.x, wp.z, poly);
                                      }),
                       furn.end());
        }
    }

    // Interior pieces outside the footprint are dropped. The facade modules of the rectangular proxy do not follow
    // the real outline either: they are replaced below by one module per bay along every footprint edge (same bays
    // and same door as city.to_mesh). Floor slabs and the roof piece of the proxy are kept.
    auto& pls = b.placements;
    pls.erase(std::remove_if(pls.begin(), pls.end(),
                             [&](const ModularPlacement& pl) {
                                 if (pl.is_interior) return !point_in_poly_xz(pl.world_pos.x, pl.world_pos.z, poly);
                                 return pl.piece_id == "wall_window" || pl.piece_id == "wall_door" ||
                                        pl.piece_id == "balcony_slab";
                             }),
              pls.end());

    const float winding = (signed_area_xz(poly) < 0.0f) ? -1.0f : 1.0f;
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& p0 = poly[i];
        const Vec3f& p1 = poly[(i + 1) % n];
        const float ex = p1.x - p0.x, ez = p1.z - p0.z;
        const float el = std::sqrt(ex * ex + ez * ez);
        if (el < 1e-3f) continue;
        const bool solid = el < 3.0f; // Same rule as the pierced facade mesh: short edges are plain walls
        const int bays = solid ? 1 : std::max(1, static_cast<int>(std::round(el / kFacadeBayM)));
        const int door_bay = (i == 0 && !solid) ? facade_door_bay(p0, p1, b.entrance_world_pos, bays) : -1;
        const float bay_w = el / static_cast<float>(bays);
        // The module's local +Z (its front) faces the outward normal of the edge.
        const float out_x = winding * ez / el, out_z = -winding * ex / el;
        const float yaw = std::atan2(-out_x, out_z);
        for (uint32_t fl = 0; fl < b.floors; ++fl) {
            const float fy = b.center.y + static_cast<float>(fl) * b.floor_height_m;
            for (int bi = 0; bi < bays; ++bi) {
                const float t = (static_cast<float>(bi) + 0.5f) / static_cast<float>(bays);
                const char* piece = solid ? "wall_solid" : ((fl == 0 && bi == door_bay) ? "wall_door" : "wall_window");
                pls.push_back({piece, {p0.x + ex * t, fy, p0.z + ez * t}, yaw, {bay_w, b.floor_height_m, 0.35f}, b.id, fl, false});
            }
        }
    }
}

void append_polygonal_building_mesh(std::vector<Vec3f>& pos,
                                    std::vector<Vec3f>& nrm,
                                    std::vector<Vec2f>& uvs,
                                    std::vector<uint32_t>& idx,
                                    const BuildingSpec& b,
                                    bool pierce_openings = true) {
    if (b.footprint_polygon.size() < 3) return;
    std::vector<Vec3f> poly = b.footprint_polygon;
    if (signed_area_xz(poly) < 0.0f) std::reverse(poly.begin(), poly.end());
    const std::size_t n = poly.size();
    const float y0 = b.center.y - b.foundation_depth_m;
    const float y1 = b.center.y + static_cast<float>(b.floors) * b.floor_height_m;

    auto push_quad = [&](const Vec3f& a, const Vec3f& bp, const Vec3f& c, const Vec3f& d, const Vec3f& nn, float uw, float vh) {
        const uint32_t base = static_cast<uint32_t>(pos.size());
        pos.push_back(a);  pos.push_back(bp); pos.push_back(c);  pos.push_back(d);
        nrm.push_back(nn); nrm.push_back(nn); nrm.push_back(nn); nrm.push_back(nn);
        uvs.push_back({0.0f, 0.0f}); uvs.push_back({uw, 0.0f}); uvs.push_back({uw, vh}); uvs.push_back({0.0f, vh});
        // Quads are given bottom edge first along the CCW ring: (a, c, b) is the order whose geometric
        // normal matches the stored outward normal (same CCW-from-outside winding as append_oriented_box and the caps).
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 1);
        idx.push_back(base + 0); idx.push_back(base + 3); idx.push_back(base + 2);
    };

    // 1. Extrude exact wall-to-wall perimeter facades (with REAL pierced 3D door & window apertures when enabled!)
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& p0 = poly[i];
        const Vec3f& p1 = poly[(i + 1) % n];
        const float ex = p1.x - p0.x, ez = p1.z - p0.z;
        const float el = std::max(1e-4f, std::sqrt(ex * ex + ez * ez));
        const Vec3f out_n{ez / el, 0.0f, -ex / el};
        // Solid foundation skirt below ground
        push_quad({p0.x, y0, p0.z}, {p1.x, y0, p1.z}, {p1.x, b.center.y, p1.z}, {p0.x, b.center.y, p0.z}, out_n, el * 0.25f, b.foundation_depth_m * 0.25f);

        if (!pierce_openings || el < 3.0f) {
            push_quad({p0.x, b.center.y, p0.z}, {p1.x, b.center.y, p1.z}, {p1.x, y1, p1.z}, {p0.x, y1, p0.z}, out_n, el * 0.25f, (y1 - b.center.y) * 0.25f);
            continue;
        }
        // Physically split each facade bay into left/right jambs + sill + lintel around real open doors/windows!
        const int bays = std::max(1, static_cast<int>(std::round(el / kFacadeBayM)));
        // The street edge is edge 0; the door is the bay in front of the building entrance.
        const int door_bay = (i == 0) ? facade_door_bay(p0, p1, b.entrance_world_pos, bays) : -1;
        for (uint32_t fl = 0; fl < b.floors; ++fl) {
            const float fy0 = b.center.y + static_cast<float>(fl) * b.floor_height_m;
            const float fy1 = fy0 + b.floor_height_m;
            for (int bi = 0; bi < bays; ++bi) {
                const float t0 = static_cast<float>(bi) / static_cast<float>(bays);
                const float t1 = static_cast<float>(bi + 1) / static_cast<float>(bays);
                const float tw = t1 - t0;
                const bool is_door = (fl == 0 && bi == door_bay);
                const float op_l = t0 + tw * 0.24f;
                const float op_r = t1 - tw * 0.24f;
                const float sill_y = is_door ? fy0 : (fy0 + b.floor_height_m * 0.28f);
                const float lintel_y = fy0 + b.floor_height_m * (is_door ? 0.78f : 0.80f);
                auto pt_at = [&](float t, float y) -> Vec3f { return {p0.x + ex * t, y, p0.z + ez * t}; };
                // Left jamb
                push_quad(pt_at(t0, fy0), pt_at(op_l, fy0), pt_at(op_l, fy1), pt_at(t0, fy1), out_n, 0.25f, 1.0f);
                // Right jamb
                push_quad(pt_at(op_r, fy0), pt_at(t1, fy0), pt_at(t1, fy1), pt_at(op_r, fy1), out_n, 0.25f, 1.0f);
                // Top lintel above opening
                push_quad(pt_at(op_l, lintel_y), pt_at(op_r, lintel_y), pt_at(op_r, fy1), pt_at(op_l, fy1), out_n, 0.5f, 0.22f);
                // Bottom sill below window (omitted for walkable ground doorway!)
                if (!is_door) {
                    push_quad(pt_at(op_l, fy0), pt_at(op_r, fy0), pt_at(op_r, sill_y), pt_at(op_l, sill_y), out_n, 0.5f, 0.28f);
                }
            }
        }
    }

    // 2. Straight-skeleton sloped Mansard/Hip roof (inward mitered crown polygon + sloped roof skirts!)
    const float inset_d = std::clamp(std::min(b.width_m, b.depth_m) * 0.20f, 1.4f, 3.0f);
    const float roof_h = (b.roof_style == RoofStyle::Mansard) ? 3.2f : 2.6f;
    auto top_poly = inset_polygon_straight_skeleton(poly, inset_d);
    if (top_poly.size() == n) {
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3f a{poly[i].x, y1, poly[i].z};
            const Vec3f bp{poly[(i + 1) % n].x, y1, poly[(i + 1) % n].z};
            const Vec3f c{top_poly[(i + 1) % n].x, y1 + roof_h, top_poly[(i + 1) % n].z};
            const Vec3f d{top_poly[i].x, y1 + roof_h, top_poly[i].z};
            const Vec3f u{bp.x - a.x, bp.y - a.y, bp.z - a.z};
            const Vec3f v{d.x - a.x, d.y - a.y, d.z - a.z};
            Vec3f nn{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
            const float nl = std::max(1e-5f, std::sqrt(nn.x * nn.x + nn.y * nn.y + nn.z * nn.z));
            nn = {nn.x / nl, nn.y / nl, nn.z / nl};
            if (nn.y < 0.0f) nn = {-nn.x, -nn.y, -nn.z};
            push_quad(a, bp, c, d, nn, 1.0f, 1.0f);
        }
        // Cap top ridge polygon around its centroid
        Vec3f cen{0.0f, y1 + roof_h, 0.0f};
        for (const auto& p : top_poly) { cen.x += p.x; cen.z += p.z; }
        cen.x /= static_cast<float>(n); cen.z /= static_cast<float>(n);
        const uint32_t c_idx = static_cast<uint32_t>(pos.size());
        pos.push_back(cen); nrm.push_back({0.0f, 1.0f, 0.0f}); uvs.push_back({0.5f, 0.5f});
        for (std::size_t i = 0; i < n; ++i) {
            pos.push_back({top_poly[i].x, y1 + roof_h, top_poly[i].z});
            nrm.push_back({0.0f, 1.0f, 0.0f});
            uvs.push_back({0.0f, 0.0f});
        }
        for (std::size_t i = 0; i < n; ++i) {
            idx.push_back(c_idx);
            idx.push_back(c_idx + 1u + static_cast<uint32_t>((i + 1) % n));
            idx.push_back(c_idx + 1u + static_cast<uint32_t>(i));
        }
    } else {
        // Flat parapet cap fallback for narrow polygons
        Vec3f cen{0.0f, y1, 0.0f};
        for (const auto& p : poly) { cen.x += p.x; cen.z += p.z; }
        cen.x /= static_cast<float>(n); cen.z /= static_cast<float>(n);
        const uint32_t c_idx = static_cast<uint32_t>(pos.size());
        pos.push_back(cen); nrm.push_back({0.0f, 1.0f, 0.0f}); uvs.push_back({0.5f, 0.5f});
        for (std::size_t i = 0; i < n; ++i) {
            pos.push_back({poly[i].x, y1, poly[i].z});
            nrm.push_back({0.0f, 1.0f, 0.0f});
            uvs.push_back({0.0f, 0.0f});
        }
        for (std::size_t i = 0; i < n; ++i) {
            idx.push_back(c_idx);
            idx.push_back(c_idx + 1u + static_cast<uint32_t>((i + 1) % n));
            idx.push_back(c_idx + 1u + static_cast<uint32_t>(i));
        }
    }
}

// Planar Half-Edge Minimal-Cycle Extractor: discovers all closed City Blocks from the road CurveNetwork!
// out_edge_clearance (optional) receives, per returned block and per polygon edge i (polygon[i] -> polygon[i + 1]),
// the distance from that straight edge to the inner border of the real road: half total width (carriageway +
// sidewalks) plus how far the curved road centreline bows into the block.
std::vector<CityBlock> extract_city_blocks(const CurveNetwork& net,
                                           std::vector<std::vector<float>>* out_edge_clearance = nullptr) {
    struct HalfEdge {
        uint32_t from = 0;
        uint32_t to = 0;
        float angle = 0.0f;
        bool visited = false;
        uint32_t twin = UINT32_MAX;
    };

    std::vector<HalfEdge> hes;
    std::vector<std::vector<uint32_t>> out_edges(net.nodes.size());
    struct RoadRef {
        float half_w = 5.5f;
        std::size_t edge_index = 0;
    };
    std::map<std::pair<uint32_t, uint32_t>, RoadRef> road_refs;

    for (std::size_t edge_i = 0; edge_i < net.edges.size(); ++edge_i) {
        const auto& e = net.edges[edge_i];
        if (e.road_class == RoadClass::River || e.road_class == RoadClass::Rail || e.is_elevated || e.is_tunnel ||
            e.start_node >= net.nodes.size() || e.end_node >= net.nodes.size()) continue;
        if (e.start_node == e.end_node) continue;
        const Vec3f& pa = net.nodes[e.start_node].position;
        const Vec3f& pb = net.nodes[e.end_node].position;
        const uint32_t id0 = static_cast<uint32_t>(hes.size());
        const uint32_t id1 = id0 + 1u;
        hes.push_back({e.start_node, e.end_node, std::atan2(pb.z - pa.z, pb.x - pa.x), false, id1});
        hes.push_back({e.end_node, e.start_node, std::atan2(pa.z - pb.z, pa.x - pb.x), false, id0});
        out_edges[e.start_node].push_back(id0);
        out_edges[e.end_node].push_back(id1);

        const std::pair<uint32_t, uint32_t> key{std::min(e.start_node, e.end_node), std::max(e.start_node, e.end_node)};
        const float hw = e.total_width() * 0.5f;
        const auto it = road_refs.find(key);
        if (it == road_refs.end()) {
            road_refs.emplace(key, RoadRef{hw, edge_i});
        } else if (hw > it->second.half_w) {
            it->second = RoadRef{hw, edge_i};
        }
    }

    for (auto& list : out_edges) {
        // Ties are broken by half-edge index so the order never depends on the std::sort implementation.
        std::sort(list.begin(), list.end(), [&](uint32_t a, uint32_t b) {
            if (hes[a].angle != hes[b].angle) return hes[a].angle < hes[b].angle;
            return a < b;
        });
    }

    std::vector<CityBlock> blocks;
    uint32_t next_block_id = 1;
    constexpr int kMaxFaceSteps = 32;

    for (uint32_t start_he = 0; start_he < static_cast<uint32_t>(hes.size()); ++start_he) {
        if (hes[start_he].visited) continue;
        std::vector<uint32_t> walk;
        uint32_t cur = start_he;
        bool closed = false;
        for (int step = 0; step < kMaxFaceSteps; ++step) {
            if (hes[cur].visited) break;
            hes[cur].visited = true;
            walk.push_back(hes[cur].from);
            const uint32_t v = hes[cur].to;
            const auto& adj = out_edges[v];
            // Find twin in adj(v), then step to the next CW edge (minimal interior face!). At a dead end the only
            // outgoing edge is the twin itself, so the walk turns back along the stub and the face still closes.
            std::size_t pos = 0;
            for (; pos < adj.size(); ++pos) {
                if (adj[pos] == hes[cur].twin) break;
            }
            if (pos >= adj.size()) break;
            const uint32_t next_he = adj[(pos + adj.size() - 1u) % adj.size()];
            if (next_he == start_he) {
                closed = true;
                break;
            }
            cur = next_he;
        }
        if (!closed) continue;

        // Remove dead-end stubs (X, tip, X) from the walk so the block outline is a simple ring of real road edges.
        std::vector<uint32_t> cycle_nodes;
        cycle_nodes.reserve(walk.size());
        for (const uint32_t nid : walk) {
            if (cycle_nodes.size() >= 2 && cycle_nodes[cycle_nodes.size() - 2] == nid) {
                cycle_nodes.pop_back();
            } else {
                cycle_nodes.push_back(nid);
            }
        }
        bool trimmed = true;
        while (trimmed && cycle_nodes.size() >= 3) {
            trimmed = false;
            if (cycle_nodes.back() == cycle_nodes[1]) {
                // ring = [tip, X, ..., X]: the walk started on a stub tip
                cycle_nodes.erase(cycle_nodes.begin());
                cycle_nodes.pop_back();
                trimmed = true;
            } else if (cycle_nodes[cycle_nodes.size() - 2] == cycle_nodes.front()) {
                // ring = [X, ..., X, tip]: the walk ended on a stub tip
                cycle_nodes.pop_back();
                cycle_nodes.pop_back();
                trimmed = true;
            }
        }
        if (cycle_nodes.size() < 3 || cycle_nodes.size() > 10) continue;

        std::vector<Vec3f> poly;
        poly.reserve(cycle_nodes.size());
        Vec3f cent{0, 0, 0};
        for (uint32_t nid : cycle_nodes) {
            poly.push_back(net.nodes[nid].position);
            cent.x += net.nodes[nid].position.x;
            cent.y += net.nodes[nid].position.y;
            cent.z += net.nodes[nid].position.z;
        }
        const float sa = signed_area_xz(poly);
        // Keep only positively-oriented (interior) bounded blocks, filtering out the giant outer unbounded face!
        if (sa <= 750.0f || sa >= 48000.0f) continue;

        std::vector<float> clearance(cycle_nodes.size(), 5.5f);
        for (std::size_t i = 0; i < cycle_nodes.size(); ++i) {
            const uint32_t na = cycle_nodes[i];
            const uint32_t nb = cycle_nodes[(i + 1) % cycle_nodes.size()];
            const auto it = road_refs.find({std::min(na, nb), std::max(na, nb)});
            if (it == road_refs.end()) continue;
            const Vec3f& pa = net.nodes[na].position;
            const Vec3f& pb = net.nodes[nb].position;
            const float ex = pb.x - pa.x, ez = pb.z - pa.z;
            const float el = std::sqrt(ex * ex + ez * ez);
            float bow_in = 0.0f;
            if (el > 1e-3f) {
                // Inward normal of a CCW ring edge (positive signed area) is (-ez, ex) / len
                const float nx = -ez / el, nz = ex / el;
                for (const auto& sp : net.edges[it->second.edge_index].samples) {
                    const float dev = (sp.x - pa.x) * nx + (sp.z - pa.z) * nz;
                    if (std::isfinite(dev)) bow_in = std::max(bow_in, dev);
                }
            }
            clearance[i] = it->second.half_w + bow_in;
        }

        CityBlock blk;
        blk.id = next_block_id++;
        blk.polygon = std::move(poly);
        const float inv_n = 1.0f / static_cast<float>(blk.polygon.size());
        blk.centroid = {cent.x * inv_n, cent.y * inv_n, cent.z * inv_n};
        blk.area_m2 = sa;
        blk.target_elevation = blk.centroid.y;
        blocks.push_back(std::move(blk));
        if (out_edge_clearance) out_edge_clearance->push_back(std::move(clearance));
    }
    return blocks;
}

// Builds 7 real named Voronoi Urban Districts (CBD, Historic Haussmann, Commercial, Urban Park, Industrial, Residential)
std::vector<UrbanDistrict> build_voronoi_districts(const Vec3f& hub, float radius, uint32_t seed) {
    const float rot = hash_unit_f32(seed, 91u, 1u) * 2.0f * kPi;
    auto pt_at = [&](float ang, float dist) -> Vec3f {
        return {hub.x + std::cos(rot + ang) * dist, hub.y, hub.z + std::sin(rot + ang) * dist};
    };
    return {
        {1, BuildingZone::Downtown,    hub,                        radius * 0.36f, "Downtown CBD"},
        {2, BuildingZone::Historic,    pt_at(0.35f, radius * 0.44f), radius * 0.34f, "Old Quarter Haussmann"},
        {3, BuildingZone::Commercial,  pt_at(2.15f, radius * 0.48f), radius * 0.36f, "Midtown Commercial"},
        {4, BuildingZone::Park,        pt_at(3.65f, radius * 0.38f), radius * 0.24f, "Central Urban Park"},
        {5, BuildingZone::Industrial,  pt_at(4.95f, radius * 0.68f), radius * 0.38f, "Industrial Logistics"},
        {6, BuildingZone::Residential, pt_at(1.25f, radius * 0.80f), radius * 0.45f, "Hillside Residential"},
        {7, BuildingZone::Residential, pt_at(3.10f, radius * 0.82f), radius * 0.45f, "Valley Suburbs"},
    };
}

const UrbanDistrict& classify_district(const std::vector<UrbanDistrict>& districts, float wx, float wz) {
    const UrbanDistrict* best = &districts.front();
    float best_score = 1e18f;
    for (const auto& d : districts) {
        const float dx = wx - d.center.x;
        const float dz = wz - d.center.z;
        const float norm_d = std::sqrt(dx * dx + dz * dz) / std::max(10.0f, d.radius_m);
        if (norm_d < best_score) {
            best_score = norm_d;
            best = &d;
        }
    }
    return *best;
}

// Populates coherent furniture inside a room while respecting door/circulation zones.
void populate_room_furniture(RoomSpec& room, uint32_t seed) {
    const float cx = (room.min_x + room.max_x) * 0.5f;
    const float cz = (room.min_z + room.max_z) * 0.5f;
    const float w = room.max_x - room.min_x;
    const float d = room.max_z - room.min_z;
    if (w < 2.0f || d < 2.0f) return;

    switch (room.type) {
        case RoomType::LivingRoom:
            room.furniture.push_back({"sofa", {cx, 0.0f, room.min_z + 0.75f}, 0.0f, {std::min(2.2f, w * 0.6f), 0.85f, 0.9f}});
            room.furniture.push_back({"table", {cx, 0.0f, cz}, 0.0f, {1.1f, 0.45f, 0.65f}});
            room.furniture.push_back({"shelf", {room.max_x - 0.35f, 0.0f, cz}, kPi * 0.5f, {1.4f, 1.9f, 0.4f}});
            break;
        case RoomType::Bedroom:
            room.furniture.push_back({"bed", {cx, 0.0f, room.min_z + 1.15f}, 0.0f, {1.6f, 0.6f, 2.0f}});
            room.furniture.push_back({"desk", {room.min_x + 0.7f, 0.0f, room.max_z - 0.55f}, kPi, {1.2f, 0.75f, 0.6f}});
            room.furniture.push_back({"lamp", {room.min_x + 0.4f, 0.75f, room.max_z - 0.45f}, 0.0f, {0.25f, 0.4f, 0.25f}});
            break;
        case RoomType::Kitchen:
            room.furniture.push_back({"counter", {cx, 0.0f, room.min_z + 0.4f}, 0.0f, {std::min(2.6f, w * 0.75f), 0.9f, 0.65f}});
            room.furniture.push_back({"table", {cx, 0.0f, cz + 0.35f}, 0.0f, {1.2f, 0.75f, 0.85f}});
            room.furniture.push_back({"chair", {cx - 0.5f, 0.0f, cz + 0.95f}, kPi, {0.45f, 0.9f, 0.45f}});
            break;
        case RoomType::Bathroom:
            room.furniture.push_back({"counter", {cx, 0.0f, room.min_z + 0.35f}, 0.0f, {std::min(1.4f, w * 0.65f), 0.85f, 0.55f}});
            break;
        case RoomType::Office:
            room.furniture.push_back({"desk", {cx, 0.0f, cz}, 0.0f, {1.8f, 0.75f, 0.85f}});
            room.furniture.push_back({"chair", {cx, 0.0f, cz - 0.70f}, 0.0f, {0.55f, 1.0f, 0.55f}});
            room.furniture.push_back({"shelf", {room.min_x + 0.35f, 0.0f, cz}, -kPi * 0.5f, {1.6f, 2.0f, 0.4f}});
            break;
        case RoomType::Shop:
            room.furniture.push_back({"counter", {cx, 0.0f, room.min_z + 0.9f}, 0.0f, {std::min(3.2f, w * 0.7f), 1.0f, 0.75f}});
            room.furniture.push_back({"shelf", {room.min_x + 0.45f, 0.0f, cz}, -kPi * 0.5f, {std::min(2.4f, d * 0.6f), 1.8f, 0.45f}});
            room.furniture.push_back({"shelf", {room.max_x - 0.45f, 0.0f, cz}, kPi * 0.5f, {std::min(2.4f, d * 0.6f), 1.8f, 0.45f}});
            break;
        case RoomType::Storage:
            room.furniture.push_back({"shelf", {cx, 0.0f, room.min_z + 0.6f}, 0.0f, {std::min(3.6f, w * 0.75f), 2.4f, 0.8f}});
            room.furniture.push_back({"shelf", {cx, 0.0f, room.max_z - 0.6f}, kPi, {std::min(3.6f, w * 0.75f), 2.4f, 0.8f}});
            break;
        case RoomType::Lobby:
            if (hash_unit_f32(seed, room.id, 9u) > 0.35f) {
                room.furniture.push_back({"desk", {room.min_x + 1.0f, 0.0f, cz}, -kPi * 0.5f, {1.4f, 0.95f, 0.65f}});
            }
            break;
        default:
            break;
    }
}

// Unified CGA Structural Grid + Multi-Typology BSP Interior Solver:
// Exterior openings, CGA wings/balconies/roofs, and BSP interior partitions share exact grid_unit lines
// so ZERO interior walls EVER bisect an exterior window!
void build_coherent_building(BuildingSpec& b,
                             float grid_unit,
                             uint32_t seed,
                             uint32_t& out_window_conflicts) {
    const int nx = std::max(2, static_cast<int>(std::round(b.width_m / grid_unit)));
    const int nz = std::max(2, static_cast<int>(std::round(b.depth_m / grid_unit)));
    b.width_m = static_cast<float>(nx) * grid_unit;
    b.depth_m = static_cast<float>(nz) * grid_unit;

    const float half_w = b.width_m * 0.5f;
    const float half_d = b.depth_m * 0.5f;
    const float fh = b.floor_height_m;

    // 1. Ground-floor street entrance at bay 0 center on +Z (front/street) wall.
    const float entrance_local_x = -half_w + grid_unit * 0.5f;
    b.entrance_world_pos = b.local_to_world({entrance_local_x, 0.0f, half_d + 0.4f});

    // 2. Generate exterior facade openings & modular facade placements aligned to grid_unit bays.
    for (uint32_t f = 0; f < b.floors; ++f) {
        const float fy = static_cast<float>(f) * fh;

        b.placements.push_back({"floor_slab", b.local_to_world({0.0f, fy, 0.0f}), b.yaw_rad, {b.width_m, 0.25f, b.depth_m}, b.id, f, false});
        if (f + 1 == b.floors) {
            const char* roof_piece = (b.roof_style == RoofStyle::Gable || b.roof_style == RoofStyle::Hip) ? "roof_pitched"
                                   : ((b.roof_style == RoofStyle::Mansard) ? "roof_mansard"
                                   : ((b.roof_style == RoofStyle::Sawtooth) ? "roof_sawtooth" : "roof_slab"));
            b.placements.push_back({roof_piece, b.local_to_world({0.0f, fy + fh, 0.0f}), b.yaw_rad, {b.width_m + 0.4f, 0.35f, b.depth_m + 0.4f}, b.id, f, false});
        }
        if (b.has_balconies && f > 0 && f + 1 < b.floors) {
            b.placements.push_back({"balcony_slab", b.local_to_world({0.0f, fy, half_d + 0.65f}), b.yaw_rad, {b.width_m * 0.72f, 0.85f, 1.2f}, b.id, f, false});
        }

        for (int ix = 0; ix < nx; ++ix) {
            const float bx = -half_w + (static_cast<float>(ix) + 0.5f) * grid_unit;
            const bool is_front_door = (f == 0 && ix == 0);
            b.exterior_openings.push_back({0u, (static_cast<float>(ix) + 0.5f) * grid_unit,
                                           is_front_door ? 1.5f : 1.6f, is_front_door ? 2.4f : 1.6f, f, is_front_door});
            b.placements.push_back({is_front_door ? "wall_door" : "wall_window",
                                    b.local_to_world({bx, fy, half_d}), b.yaw_rad,
                                    {grid_unit, fh, 0.35f}, b.id, f, false});

            b.exterior_openings.push_back({2u, (static_cast<float>(ix) + 0.5f) * grid_unit, 1.5f, 1.5f, f, false});
            b.placements.push_back({"wall_window",
                                    b.local_to_world({bx, fy, -half_d}), b.yaw_rad + kPi,
                                    {grid_unit, fh, 0.35f}, b.id, f, false});
        }

        for (int iz = 0; iz < nz; ++iz) {
            const float bz = -half_d + (static_cast<float>(iz) + 0.5f) * grid_unit;
            b.placements.push_back({"wall_window",
                                    b.local_to_world({half_w, fy, bz}), b.yaw_rad - kPi * 0.5f,
                                    {grid_unit, fh, 0.35f}, b.id, f, false});
            b.placements.push_back({"wall_window",
                                    b.local_to_world({-half_w, fy, bz}), b.yaw_rad + kPi * 0.5f,
                                    {grid_unit, fh, 0.35f}, b.id, f, false});
        }
    }

    // 3. Multi-Typology BSP Interior Floorplan Solver (STRICTLY aligned on grid_unit lines -> 0 conflicts!)
    uint32_t next_room_id = 1;
    const float split_x = -half_w + grid_unit; // Col 0 = Lobby/Corridor + Stairwell core
    const float stair_z_split = 0.0f;
    std::vector<uint32_t> floor_stair_room_ids(b.floors, 0);

    auto check_x_split = [&](uint32_t floor_idx, float x_coord) {
        const float off_from_left = x_coord + half_w;
        for (const auto& op : b.exterior_openings) {
            if (op.floor_index == floor_idx && (op.wall_side == 0u || op.wall_side == 2u)) {
                const float op_min = op.offset_m - op.width_m * 0.5f;
                const float op_max = op.offset_m + op.width_m * 0.5f;
                if (off_from_left > op_min + 0.05f && off_from_left < op_max - 0.05f) {
                    ++out_window_conflicts;
                }
            }
        }
    };

    for (uint32_t f = 0; f < b.floors; ++f) {
        const float fy = static_cast<float>(f) * fh;
        FloorPlan fp;
        fp.floor_index = f;
        fp.elevation_y = b.center.y + fy;

        RoomSpec circ{next_room_id++, f, (f == 0) ? RoomType::Lobby : RoomType::Corridor, -half_w, split_x, stair_z_split, half_d, fh, {}, {}};
        RoomSpec stair{next_room_id++, f, RoomType::Stairwell, -half_w, split_x, -half_d, stair_z_split, fh, {}, {}};
        floor_stair_room_ids[f] = stair.id;

        circ.connected_rooms.push_back(stair.id);
        stair.connected_rooms.push_back(circ.id);
        if (f > 0) {
            stair.connected_rooms.push_back(floor_stair_room_ids[f - 1]);
            b.placements.push_back({"stair_flight",
                                    b.local_to_world({(stair.min_x + stair.max_x) * 0.5f, fy - fh, (stair.min_z + stair.max_z) * 0.5f}),
                                    b.yaw_rad, {grid_unit * 0.8f, fh, half_d * 0.85f}, b.id, f, true});
        }

        b.placements.push_back({"interior_partition", b.local_to_world({split_x, fy, 0.0f}), b.yaw_rad + kPi * 0.5f, {b.depth_m, fh, 0.18f}, b.id, f, true});
        check_x_split(f, split_x);

        std::vector<RoomSpec> bsp_rooms;
        if (b.zone == BuildingZone::Industrial) {
            // Large open industrial warehouse bay + optional corner office!
            RoomSpec hall{next_room_id++, f, (f == 0) ? RoomType::Storage : RoomType::Office, split_x, half_w, -half_d, half_d, fh, {circ.id}, {}};
            circ.connected_rooms.push_back(hall.id);
            bsp_rooms.push_back(std::move(hall));
        } else {
            // BSP recursive split of [split_x .. +half_w] along Z (and optionally X when nx >= 4!)
            const int z_split_idx = std::max(1, nz / 2);
            const float mid_z = -half_d + static_cast<float>(z_split_idx) * grid_unit;
            b.placements.push_back({"interior_partition", b.local_to_world({(split_x + half_w) * 0.5f, fy, mid_z}), b.yaw_rad, {half_w - split_x, fh, 0.18f}, b.id, f, true});

            RoomSpec front_r{next_room_id++, f, RoomType::LivingRoom, split_x, half_w, mid_z, half_d, fh, {circ.id}, {}};
            if (f == 0 && (b.zone == BuildingZone::Downtown || b.zone == BuildingZone::Commercial || b.zone == BuildingZone::Historic)) {
                front_r.type = RoomType::Shop;
            } else if (b.zone == BuildingZone::Downtown) {
                front_r.type = RoomType::Office;
            }
            circ.connected_rooms.push_back(front_r.id);

            if (nx >= 4) {
                // Split back wing along exact X bay line -> Bedroom + Bathroom OR Office + Storage!
                const float mid_x = -half_w + static_cast<float>(1 + (nx - 1) / 2) * grid_unit;
                b.placements.push_back({"interior_partition", b.local_to_world({mid_x, fy, (-half_d + mid_z) * 0.5f}),
                                        b.yaw_rad + kPi * 0.5f, {mid_z + half_d, fh, 0.18f}, b.id, f, true});
                check_x_split(f, mid_x);

                RoomSpec back_a{next_room_id++, f,
                                (b.zone == BuildingZone::Downtown) ? RoomType::Office : ((f == 0) ? RoomType::Kitchen : RoomType::Bedroom),
                                split_x, mid_x, -half_d, mid_z, fh, {front_r.id}, {}};
                RoomSpec back_b{next_room_id++, f,
                                (b.zone == BuildingZone::Downtown) ? RoomType::Storage : RoomType::Bathroom,
                                mid_x, half_w, -half_d, mid_z, fh, {back_a.id}, {}};
                front_r.connected_rooms.push_back(back_a.id);
                back_a.connected_rooms.push_back(back_b.id);
                bsp_rooms.push_back(std::move(front_r));
                bsp_rooms.push_back(std::move(back_a));
                bsp_rooms.push_back(std::move(back_b));
            } else {
                RoomSpec back_r{next_room_id++, f,
                                (b.zone == BuildingZone::Downtown) ? RoomType::Office : ((f == 0) ? RoomType::Kitchen : RoomType::Bedroom),
                                split_x, half_w, -half_d, mid_z, fh, {front_r.id}, {}};
                front_r.connected_rooms.push_back(back_r.id);
                bsp_rooms.push_back(std::move(front_r));
                bsp_rooms.push_back(std::move(back_r));
            }
        }

        populate_room_furniture(circ, seed + b.id * 17u);
        fp.rooms.push_back(std::move(circ));
        fp.rooms.push_back(std::move(stair));
        for (std::size_t ri = 0; ri < bsp_rooms.size(); ++ri) {
            populate_room_furniture(bsp_rooms[ri], seed + b.id * 31u + f * 7u + static_cast<uint32_t>(ri));
            fp.rooms.push_back(std::move(bsp_rooms[ri]));
        }
        b.floorplans.push_back(std::move(fp));
    }

    for (uint32_t f = 0; f + 1 < b.floors; ++f) {
        b.floorplans[f].rooms[1].connected_rooms.push_back(floor_stair_room_ids[f + 1]);
    }
}

void append_oriented_box(std::vector<Vec3f>& pos,
                         std::vector<Vec3f>& nrm,
                         std::vector<Vec2f>& uvs,
                         std::vector<uint32_t>& idx,
                         const Vec3f& world_center,
                         float yaw_rad,
                         float sx,
                         float sy,
                         float sz) {
    const float hx = sx * 0.5f, hy = sy * 0.5f, hz = sz * 0.5f;
    const float c = std::cos(yaw_rad), s = std::sin(yaw_rad);
    auto xform_pt = [&](float x, float y, float z) -> Vec3f {
        return {world_center.x + x * c - z * s, world_center.y + y, world_center.z + x * s + z * c};
    };
    auto xform_dir = [&](float x, float y, float z) -> Vec3f {
        return {x * c - z * s, y, x * s + z * c};
    };

    struct Face { Vec3f n; Vec3f v[4]; };
    const Face faces[6] = {
        {{0, 0, 1},  {{-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz}}},
        {{0, 0, -1}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, hy, -hz}, {hx, hy, -hz}}},
        {{1, 0, 0},  {{hx, -hy, hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}}},
        {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, -hy, hz}, {-hx, hy, hz}, {-hx, hy, -hz}}},
        {{0, 1, 0},  {{-hx, hy, hz}, {hx, hy, hz}, {hx, hy, -hz}, {-hx, hy, -hz}}},
        {{0, -1, 0}, {{-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {-hx, -hy, hz}}},
    };

    for (const auto& f : faces) {
        const uint32_t base = static_cast<uint32_t>(pos.size());
        const Vec3f wn = xform_dir(f.n.x, f.n.y, f.n.z);
        pos.push_back(xform_pt(f.v[0].x, f.v[0].y, f.v[0].z));
        pos.push_back(xform_pt(f.v[1].x, f.v[1].y, f.v[1].z));
        pos.push_back(xform_pt(f.v[2].x, f.v[2].y, f.v[2].z));
        pos.push_back(xform_pt(f.v[3].x, f.v[3].y, f.v[3].z));
        for (int k = 0; k < 4; ++k) nrm.push_back(wn);
        uvs.push_back({0.0f, 0.0f}); uvs.push_back({1.0f, 0.0f});
        uvs.push_back({1.0f, 1.0f}); uvs.push_back({0.0f, 1.0f});
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

} // namespace

void register_city_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    // 1. city.generate_buildings (Planar City Blocks + Voronoi Districts + Civil Block Terracing + OBB Parcel Subdivision + CGA Shapes + BSP Interiors)
    registry.register_op({
        "city.generate_buildings",
        "City",
        "Extracts planar City Blocks, classifies Voronoi Urban Districts, terraces urban blocks, subdivides street-facing OBB Parcels (corners, courtyards, parks, industrial), and solves coherent CGA + BSP interior buildings.",
        1,
        1,
        {
            {"seed", "Seed", "Deterministic city seed", int64_t{3030}},
            {"grid_unit_m", "Modular Grid Unit (m)", "Structural bay size matching MeshShade modular kit", 4.0},
            {"floor_height_m", "Floor Height (m)", "Story height in meters", 3.2},
            {"max_buildings", "Max Buildings", "Maximum buildings to place", int64_t{80}},
            {"lot_spacing_m", "Lot Spacing (m)", "Nominal parcel frontage spacing along streets", 22.0},
            {"setback_m", "Sidewalk Setback (m)", "Clearance from road edge to facade", 4.0},
            {"terrace_blocks", "Civil Block Terracing", "Smoothly flatten terrain inside urban city blocks", true},
            {"terrace_falloff_m", "Terrace Falloff (m)", "Distance over which block terracing fades in from the block edge (0 = hard edge)", 12.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "city.generate_buildings requires Heightfield and CurveNetwork on input 0";
                return res;
            }

            const auto& in_hf = *inputs[0].heightfield;
            const auto& net = *inputs[0].curves;
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;
            const std::size_t n_cells = static_cast<std::size_t>(in_hf.width) * in_hf.height;
            if (in_hf.width < 2u || in_hf.height < 2u || hcol->size() < n_cells) {
                res.error = "city.generate_buildings requires a heightfield of at least 2x2 cells with a complete 'height' layer";
                return res;
            }
            FloatColumnPtr road_mask = in_hf.layer("road_mask");
            FloatColumnPtr water_mask = in_hf.layer("water_mask");
            if (road_mask && road_mask->size() < n_cells) road_mask.reset();
            if (water_mask && water_mask->size() < n_cells) water_mask.reset();

            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 3030));
            const float grid_unit = static_cast<float>(std::clamp(param_f64(node, "grid_unit_m", 4.0), 2.0, 8.0));
            const float floor_h = static_cast<float>(std::clamp(param_f64(node, "floor_height_m", 3.2), 2.5, 5.0));
            const std::size_t max_bldgs = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_buildings", 80), 1, 5000));
            const float lot_spacing = static_cast<float>(std::clamp(param_f64(node, "lot_spacing_m", 22.0), 10.0, 80.0));
            const float setback = static_cast<float>(std::clamp(param_f64(node, "setback_m", 4.0), 1.5, 16.0));
            const bool do_terrace = param_bool(node, "terrace_blocks", true);
            const float terrace_falloff = static_cast<float>(std::clamp(param_f64(node, "terrace_falloff_m", 12.0), 0.0, 60.0));

            auto city = std::make_shared<CityLayout>();
            std::vector<float> heights = *hcol;
            std::vector<float> bldg_mask(n_cells, 0.0f);
            std::vector<float> urban_mask(n_cells, 0.0f);
            std::vector<float> park_mask(n_cells, 0.0f);

            // 1. Compute city center & radius from the street grid only (nodes carrying Avenue/Street/Alley edges).
            //    Rail, highway, river and orphan nodes span the whole map and must not stretch the districts.
            Vec3f city_center{in_hf.world_size_x * 0.5f, 0.0f, in_hf.world_size_z * 0.5f};
            float city_radius = in_hf.world_size_x * 0.35f;
            {
                std::vector<uint8_t> street_node(net.nodes.size(), 0u);
                std::vector<uint8_t> surface_node(net.nodes.size(), 0u);
                bool any_street = false;
                for (const auto& e : net.edges) {
                    if (e.start_node >= net.nodes.size() || e.end_node >= net.nodes.size()) continue;
                    if (e.road_class == RoadClass::River || e.road_class == RoadClass::Rail || e.is_elevated || e.is_tunnel) continue;
                    surface_node[e.start_node] = 1u;
                    surface_node[e.end_node] = 1u;
                    if (e.road_class == RoadClass::Avenue || e.road_class == RoadClass::Street || e.road_class == RoadClass::Alley) {
                        street_node[e.start_node] = 1u;
                        street_node[e.end_node] = 1u;
                        any_street = true;
                    }
                }
                // Fallback for networks without any street-class edge: every at-grade road node.
                const std::vector<uint8_t>& hub_nodes = any_street ? street_node : surface_node;
                double sum_x = 0.0, sum_z = 0.0;
                std::size_t hub_count = 0;
                for (std::size_t i = 0; i < net.nodes.size(); ++i) {
                    const Vec3f& p = net.nodes[i].position;
                    if (!hub_nodes[i] || !std::isfinite(p.x) || !std::isfinite(p.z)) continue;
                    sum_x += p.x;
                    sum_z += p.z;
                    ++hub_count;
                }
                if (hub_count > 0) {
                    city_center.x = static_cast<float>(sum_x / static_cast<double>(hub_count));
                    city_center.z = static_cast<float>(sum_z / static_cast<double>(hub_count));
                    float max_r = 120.0f;
                    for (std::size_t i = 0; i < net.nodes.size(); ++i) {
                        const Vec3f& p = net.nodes[i].position;
                        if (!hub_nodes[i] || !std::isfinite(p.x) || !std::isfinite(p.z)) continue;
                        const float d = std::sqrt((p.x - city_center.x) * (p.x - city_center.x) +
                                                  (p.z - city_center.z) * (p.z - city_center.z));
                        if (d > max_r) max_r = d;
                    }
                    city_radius = max_r;
                }
                city_center.y = sample_hf(in_hf, heights, city_center.x, city_center.z);
            }

            // 2. Build Voronoi Urban Districts & Extract Closed Planar City Blocks!
            city->districts = build_voronoi_districts(city_center, city_radius, seed);
            // Parallel to city->blocks: distance from each (straight) polygon edge to the inner border of its real road
            std::vector<std::vector<float>> block_edge_clearance;
            city->blocks = extract_city_blocks(net, &block_edge_clearance);

            // Classify each block into its Voronoi district & reserve at least 1 dedicated Urban Park block!
            bool has_park_block = false;
            for (auto& blk : city->blocks) {
                const auto& dist = classify_district(city->districts, blk.centroid.x, blk.centroid.z);
                blk.district_id = dist.id;
                blk.zone = dist.zone;
                blk.is_park = (dist.zone == BuildingZone::Park);
                if (blk.is_park) has_park_block = true;
            }
            if (!has_park_block && city->blocks.size() >= 4) {
                // Designate one prime mid-core block as the Central Urban Park!
                CityBlock* best_park = nullptr;
                float best_d = 1e9f;
                for (auto& blk : city->blocks) {
                    const float d = std::sqrt((blk.centroid.x - city_center.x) * (blk.centroid.x - city_center.x) +
                                              (blk.centroid.z - city_center.z) * (blk.centroid.z - city_center.z));
                    if (d > 55.0f && d < best_d) { best_d = d; best_park = &blk; }
                }
                if (best_park) {
                    best_park->zone = BuildingZone::Park;
                    best_park->is_park = true;
                }
            }

            // 3. Civil Engineering Block Terracing + Exact Polygon urban_mask & park_mask Stamping!
            const float cell_x = in_hf.cell_size_x();
            const float cell_z = in_hf.cell_size_z();
            for (auto& blk : city->blocks) {
                float min_x = 1e9f, max_x = -1e9f, min_z = 1e9f, max_z = -1e9f;
                float sum_y = 0.0f;
                for (const auto& p : blk.polygon) {
                    min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
                    min_z = std::min(min_z, p.z); max_z = std::max(max_z, p.z);
                    sum_y += sample_hf(in_hf, heights, p.x, p.z);
                }
                blk.target_elevation = sum_y / static_cast<float>(blk.polygon.size());

                const int32_t x0 = std::max(0, static_cast<int32_t>(std::floor(min_x / cell_x)));
                const int32_t x1 = std::min(static_cast<int32_t>(in_hf.width) - 1, static_cast<int32_t>(std::ceil(max_x / cell_x)));
                const int32_t z0 = std::max(0, static_cast<int32_t>(std::floor(min_z / cell_z)));
                const int32_t z1 = std::min(static_cast<int32_t>(in_hf.height) - 1, static_cast<int32_t>(std::ceil(max_z / cell_z)));

                const bool is_paved_zone = (blk.zone == BuildingZone::Downtown || blk.zone == BuildingZone::Historic ||
                                            blk.zone == BuildingZone::Commercial || blk.zone == BuildingZone::Industrial);
                const float terrace_k = (blk.zone == BuildingZone::Downtown || blk.zone == BuildingZone::Historic) ? 0.68f
                                      : ((blk.zone == BuildingZone::Industrial || blk.zone == BuildingZone::Commercial) ? 0.58f : 0.25f);

                for (int32_t gz = z0; gz <= z1; ++gz) {
                    const float wz = static_cast<float>(gz) * cell_z;
                    for (int32_t gx = x0; gx <= x1; ++gx) {
                        const float wx = static_cast<float>(gx) * cell_x;
                        if (!point_in_poly_xz(wx, wz, blk.polygon)) continue;
                        const std::size_t gidx = static_cast<std::size_t>(gz) * in_hf.width + static_cast<std::size_t>(gx);
                        if (water_mask && (*water_mask)[gidx] > 0.05f) continue;

                        if (blk.is_park) {
                            park_mask[gidx] = 1.0f;
                        } else if (is_paved_zone) {
                            urban_mask[gidx] = std::max(urban_mask[gidx], (blk.zone == BuildingZone::Downtown || blk.zone == BuildingZone::Historic) ? 0.95f : 0.72f);
                        }

                        // Gently terrace urban block interior toward smooth perimeter elevation. The blend fades in
                        // with the distance from the block outline and fades out toward road shoulders, so the
                        // terrace never leaves a one-cell cliff along the street.
                        if (do_terrace) {
                            const float rm = road_mask ? (*road_mask)[gidx] : 0.0f;
                            if (rm < 0.25f) {
                                float blend = terrace_k * (1.0f - rm * 4.0f);
                                if (terrace_falloff > 0.0f) {
                                    const float edge_d = dist_to_poly_boundary_xz(wx, wz, blk.polygon);
                                    const float t = std::clamp((edge_d - 4.0f) / terrace_falloff, 0.0f, 1.0f);
                                    blend *= t * t * (3.0f - 2.0f * t);
                                }
                                heights[gidx] = heights[gidx] * (1.0f - blend) + blk.target_elevation * blend;
                            }
                        }
                    }
                }
            }

            // Collision & road/water/park clearance helpers
            struct PlacedFootprint {
                std::vector<Vec3f> ring; // World-space footprint (CCW)
                float cx = 0.0f;
                float cz = 0.0f;
                float radius = 0.0f;     // Bounding circle around (cx, cz)
            };
            std::vector<PlacedFootprint> placed; // Parallel to city->buildings
            const std::size_t no_ignore = std::numeric_limits<std::size_t>::max();

            auto make_footprint = [](const BuildingSpec& b) -> PlacedFootprint {
                PlacedFootprint fp;
                fp.ring = building_footprint_xz(b);
                for (const auto& p : fp.ring) {
                    fp.cx += p.x;
                    fp.cz += p.z;
                }
                const float inv = 1.0f / static_cast<float>(std::max<std::size_t>(1, fp.ring.size()));
                fp.cx *= inv;
                fp.cz *= inv;
                for (const auto& p : fp.ring) {
                    const float dx = p.x - fp.cx, dz = p.z - fp.cz;
                    fp.radius = std::max(fp.radius, std::sqrt(dx * dx + dz * dz));
                }
                return fp;
            };

            // Exact oriented-footprint test (separating axes) with a clear gap, so neighbours can never interpenetrate.
            auto overlaps_existing = [&](const PlacedFootprint& fp, std::size_t ignore_index) -> bool {
                for (std::size_t k = 0; k < placed.size(); ++k) {
                    if (k == ignore_index) continue;
                    const PlacedFootprint& other = placed[k];
                    const float dx = fp.cx - other.cx, dz = fp.cz - other.cz;
                    const float reach = fp.radius + other.radius + kBuildingGapM;
                    if (dx * dx + dz * dz > reach * reach) continue;
                    if (polys_overlap_xz(fp.ring, other.ring, kBuildingGapM)) return true;
                }
                return false;
            };

            auto footprint_invalid = [&](const BuildingSpec& b, bool check_bldg_mask) -> bool {
                float lx0 = 0.0f, lx1 = 0.0f, lz0 = 0.0f, lz1 = 0.0f;
                building_local_bounds(b, lx0, lx1, lz0, lz1);
                const float span_x = lx1 - lx0, span_z = lz1 - lz0;
                const float samples[5][2] = {
                    {0.0f, 0.0f},
                    {lx0 + span_x * 0.05f, lz0 + span_z * 0.05f},
                    {lx1 - span_x * 0.05f, lz0 + span_z * 0.05f},
                    {lx0 + span_x * 0.05f, lz1 - span_z * 0.05f},
                    {lx1 - span_x * 0.05f, lz1 - span_z * 0.05f},
                };
                for (const auto& s : samples) {
                    const Vec3f wp = b.local_to_world({s[0], 0.0f, s[1]});
                    if (wp.x < 8.0f || wp.x > in_hf.world_size_x - 8.0f ||
                        wp.z < 8.0f || wp.z > in_hf.world_size_z - 8.0f) return true;
                    if (road_mask && sample_hf(in_hf, *road_mask, wp.x, wp.z) > 0.22f) return true;
                    if (water_mask && sample_hf(in_hf, *water_mask, wp.x, wp.z) > 0.08f) return true;
                    if (sample_hf(in_hf, park_mask, wp.x, wp.z) > 0.35f) return true;
                }
                if (check_bldg_mask) {
                    // Interior probes against the footprints stamped so far (kept away from the rim, where a
                    // neighbour's stamp is inflated by its 0.75 m apron; bilinear so the result does not depend on
                    // which grid node the probe truncates to).
                    const float inner[5][2] = {
                        {(lx0 + lx1) * 0.5f, (lz0 + lz1) * 0.5f},
                        {lx0 + span_x * 0.3f, lz0 + span_z * 0.3f},
                        {lx1 - span_x * 0.3f, lz0 + span_z * 0.3f},
                        {lx0 + span_x * 0.3f, lz1 - span_z * 0.3f},
                        {lx1 - span_x * 0.3f, lz1 - span_z * 0.3f},
                    };
                    for (const auto& s : inner) {
                        const Vec3f wp = b.local_to_world({s[0], 0.0f, s[1]});
                        if (sample_hf_bilinear(in_hf, bldg_mask, wp.x, wp.z) > 0.5f) return true;
                    }
                }
                return false;
            };

            auto stamp_rect_mask = [&](const BuildingSpec& b, bool with_urban) {
                float lx0 = 0.0f, lx1 = 0.0f, lz0 = 0.0f, lz1 = 0.0f;
                building_local_bounds(b, lx0, lx1, lz0, lz1);
                const float ext_x = std::max(std::abs(lx0), std::abs(lx1));
                const float ext_z = std::max(std::abs(lz0), std::abs(lz1));
                const float r = std::sqrt(ext_x * ext_x + ext_z * ext_z) + 0.75f;
                const float urban_r = (b.zone == BuildingZone::Downtown || b.zone == BuildingZone::Historic) ? 28.0f
                                    : ((b.zone == BuildingZone::Commercial || b.zone == BuildingZone::Industrial) ? 20.0f : 10.0f);
                const float max_r = with_urban ? std::max(r, urban_r) : r;
                const int32_t x0 = std::max(0, static_cast<int32_t>(std::floor((b.center.x - max_r) / cell_x)));
                const int32_t x1 = std::min(static_cast<int32_t>(in_hf.width) - 1, static_cast<int32_t>(std::ceil((b.center.x + max_r) / cell_x)));
                const int32_t z0 = std::max(0, static_cast<int32_t>(std::floor((b.center.z - max_r) / cell_z)));
                const int32_t z1 = std::min(static_cast<int32_t>(in_hf.height) - 1, static_cast<int32_t>(std::ceil((b.center.z + max_r) / cell_z)));
                // Inverse of BuildingSpec::local_to_world (world offset -> building local frame)
                const float c = std::cos(-b.yaw_rad), s = std::sin(-b.yaw_rad);
                const float u_str = (b.zone == BuildingZone::Downtown || b.zone == BuildingZone::Historic) ? 0.95f
                                  : ((b.zone == BuildingZone::Commercial || b.zone == BuildingZone::Industrial) ? 0.78f : 0.32f);
                for (int32_t gz = z0; gz <= z1; ++gz) {
                    const float wz = static_cast<float>(gz) * cell_z - b.center.z;
                    for (int32_t gx = x0; gx <= x1; ++gx) {
                        const std::size_t gidx = static_cast<std::size_t>(gz) * in_hf.width + static_cast<std::size_t>(gx);
                        const float wx = static_cast<float>(gx) * cell_x - b.center.x;
                        const float lx = wx * c - wz * s, lz = wx * s + wz * c;
                        if (lx >= lx0 - 0.75f && lx <= lx1 + 0.75f && lz >= lz0 - 0.75f && lz <= lz1 + 0.75f) bldg_mask[gidx] = 1.0f;
                        if (with_urban && (!water_mask || (*water_mask)[gidx] < 0.04f) && park_mask[gidx] < 0.35f) {
                            const float d = std::sqrt(wx * wx + wz * wz);
                            if (d < urban_r) {
                                const float t = 1.0f - (d / urban_r);
                                urban_mask[gidx] = std::max(urban_mask[gidx], t * t * (3.0f - 2.0f * t) * u_str);
                            }
                        }
                    }
                }
            };

            // Rasterize an exact footprint polygon into bldg_mask (and optionally urban_mask)
            auto stamp_polygon_mask = [&](const std::vector<Vec3f>& poly, bool with_urban) {
                if (poly.size() < 3) return;
                float pminx = poly[0].x, pmaxx = poly[0].x, pminz = poly[0].z, pmaxz = poly[0].z;
                for (const auto& pv : poly) {
                    pminx = std::min(pminx, pv.x); pmaxx = std::max(pmaxx, pv.x);
                    pminz = std::min(pminz, pv.z); pmaxz = std::max(pmaxz, pv.z);
                }
                const int32_t px0 = std::max(0, static_cast<int32_t>(std::floor((pminx - 1.0f) / cell_x)));
                const int32_t px1 = std::min(static_cast<int32_t>(in_hf.width) - 1, static_cast<int32_t>(std::ceil((pmaxx + 1.0f) / cell_x)));
                const int32_t pz0 = std::max(0, static_cast<int32_t>(std::floor((pminz - 1.0f) / cell_z)));
                const int32_t pz1 = std::min(static_cast<int32_t>(in_hf.height) - 1, static_cast<int32_t>(std::ceil((pmaxz + 1.0f) / cell_z)));
                for (int32_t gz = pz0; gz <= pz1; ++gz) {
                    const float wz = static_cast<float>(gz) * cell_z;
                    for (int32_t gx = px0; gx <= px1; ++gx) {
                        const float wx = static_cast<float>(gx) * cell_x;
                        if (point_in_poly_xz(wx, wz, poly)) {
                            const std::size_t gidx = static_cast<std::size_t>(gz) * in_hf.width + static_cast<std::size_t>(gx);
                            bldg_mask[gidx] = 1.0f;
                            if (with_urban) urban_mask[gidx] = std::max(urban_mask[gidx], 0.95f);
                        }
                    }
                }
            };

            auto stamp_building_mask = [&](const BuildingSpec& b, bool with_urban) {
                if (b.shape == BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 3) {
                    stamp_polygon_mask(b.footprint_polygon, with_urban);
                } else {
                    stamp_rect_mask(b, with_urban);
                }
            };

            uint32_t next_bldg_id = 1;
            uint32_t next_parcel_id = 1;
            uint32_t attempt = 0;

            auto try_place_parcel_building = [&](const Vec3f& road_pt, float face_x, float face_z,
                                                 float road_half_w, BuildingZone zone,
                                                 uint32_t district_id, uint32_t block_id, bool is_corner) {
                if (city->buildings.size() >= max_bldgs || zone == BuildingZone::Park) return;
                ++attempt;

                const float dist_hub = std::sqrt((road_pt.x - city_center.x) * (road_pt.x - city_center.x) +
                                                 (road_pt.z - city_center.z) * (road_pt.z - city_center.z));

                BuildingSpec b;
                b.id = next_bldg_id;
                b.zone = zone;
                b.district_id = district_id;
                b.block_id = block_id;
                b.is_corner = is_corner;
                b.floor_height_m = floor_h;

                const float r1 = hash_unit_f32(seed, attempt, 1u);
                const float r2 = hash_unit_f32(seed, attempt, 2u);
                const float r3 = hash_unit_f32(seed, attempt, 3u);
                const float r4 = hash_unit_f32(seed, attempt, 4u);

                int min_width_units = 3; // Narrowest frontage this zone normally produces (see the ranges below)
                if (zone == BuildingZone::Downtown) {
                    const float core_t = std::clamp(1.0f - dist_hub / std::max(120.0f, city_radius * 0.55f), 0.0f, 1.0f);
                    b.width_m = grid_unit * static_cast<float>(3 + static_cast<int>(r1 * 3.0f));
                    b.depth_m = grid_unit * static_cast<float>(3 + static_cast<int>(r2 * 2.5f));
                    b.floors = static_cast<uint32_t>(std::clamp(5.0f + core_t * 6.5f + r3 * (4.5f + core_t * 4.0f), 5.0f, 16.0f));
                    if (r4 > 0.72f && b.floors >= 7) {
                        b.shape = BuildingFootprintShape::Cylindrical;
                        b.roof_style = RoofStyle::DomeCrown;
                    } else if (is_corner || r4 < 0.35f) {
                        b.shape = BuildingFootprintShape::LShape;
                        b.roof_style = RoofStyle::FlatParapet;
                        b.setback_floors = (b.floors >= 8) ? 3u : 0u;
                    } else {
                        b.shape = BuildingFootprintShape::SteppedTower;
                        b.roof_style = RoofStyle::FlatParapet;
                        b.setback_floors = (b.floors >= 7) ? (2u + (attempt % 3u)) : 0u;
                    }
                } else if (zone == BuildingZone::Historic) {
                    // European Haussmann Perimeter & Courtyard Blocks!
                    b.width_m = grid_unit * static_cast<float>(3 + static_cast<int>(r1 * 2.5f));
                    b.depth_m = grid_unit * static_cast<float>(3 + static_cast<int>(r2 * 2.0f));
                    b.floors = 4u + static_cast<uint32_t>(r3 * 2.4f);
                    b.shape = is_corner ? BuildingFootprintShape::LShape
                                        : ((r4 > 0.45f) ? BuildingFootprintShape::UShapeCourtyard : BuildingFootprintShape::Rectangular);
                    b.roof_style = RoofStyle::Mansard;
                    b.has_balconies = (r4 > 0.35f);
                } else if (zone == BuildingZone::Commercial) {
                    b.width_m = grid_unit * static_cast<float>(3 + static_cast<int>(r1 * 2.2f));
                    b.depth_m = grid_unit * static_cast<float>(3 + static_cast<int>(r2 * 1.6f));
                    b.floors = 3u + static_cast<uint32_t>(r3 * 3.5f);
                    b.shape = is_corner ? BuildingFootprintShape::LShape : BuildingFootprintShape::Rectangular;
                    b.roof_style = (r4 > 0.50f) ? RoofStyle::Mansard : RoofStyle::FlatParapet;
                    b.has_balconies = (b.roof_style == RoofStyle::FlatParapet);
                } else if (zone == BuildingZone::Industrial) {
                    // Wide Industrial Factories, Sawtooth Warehouses & Logistics Hubs!
                    b.width_m = grid_unit * static_cast<float>(4 + static_cast<int>(r1 * 3.0f));
                    b.depth_m = grid_unit * static_cast<float>(3 + static_cast<int>(r2 * 2.5f));
                    b.floors = 1u + static_cast<uint32_t>(r3 * 1.6f);
                    b.floor_height_m = std::max(floor_h, 4.4f);
                    b.shape = BuildingFootprintShape::IndustrialHall;
                    b.roof_style = RoofStyle::Sawtooth;
                    min_width_units = 4;
                } else {
                    // Residential Townhouses & Suburban Villas
                    min_width_units = 2;
                    b.width_m = grid_unit * static_cast<float>(2 + static_cast<int>(r1 * 2.0f));
                    b.depth_m = grid_unit * static_cast<float>(2 + static_cast<int>(r2 * 1.5f));
                    b.floors = 1u + static_cast<uint32_t>(r3 * 2.4f);
                    b.shape = (r4 > 0.72f) ? BuildingFootprintShape::LShape : BuildingFootprintShape::Rectangular;
                    b.roof_style = (r4 > 0.5f) ? RoofStyle::Gable : RoofStyle::Hip;
                }

                // Move inward away from street (opposite of street-facing normal face_x, face_z)
                const float offset = road_half_w + setback + b.depth_m * 0.5f;
                const float bx = road_pt.x - face_x * offset;
                const float bz = road_pt.z - face_z * offset;

                // Local +Z = (-sin(yaw), cos(yaw)) must equal the street-facing normal (face_x, face_z)
                b.yaw_rad = std::atan2(-face_x, face_z);
                b.center = {bx, sample_hf(in_hf, heights, bx, bz), bz};

                // Exact footprint test against every placed building. A frontage that does not fit between its
                // neighbours is narrowed bay by bay (down to the zone's normal minimum) before the slot is given up.
                PlacedFootprint fp = make_footprint(b);
                const float min_width = grid_unit * static_cast<float>(min_width_units);
                while (overlaps_existing(fp, no_ignore)) {
                    if (b.width_m - grid_unit < min_width - 1e-3f) return;
                    b.width_m -= grid_unit;
                    fp = make_footprint(b);
                }
                if (footprint_invalid(b, true)) return;

                CityParcel parcel;
                parcel.id = next_parcel_id++;
                parcel.block_id = block_id;
                parcel.district_id = district_id;
                parcel.zone = zone;
                parcel.center = b.center;
                parcel.yaw_rad = b.yaw_rad;
                parcel.width_m = b.width_m + 2.0f;
                parcel.depth_m = b.depth_m + 2.0f;
                parcel.is_corner = is_corner;
                parcel.has_courtyard = (b.shape == BuildingFootprintShape::UShapeCourtyard);
                b.parcel_id = parcel.id;

                build_coherent_building(b, grid_unit, seed, city->window_partition_conflicts);
                stamp_building_mask(b, true);

                // Sidewalk street prop right in front of street-facing buildings
                if (road_half_w > 0.1f) {
                    const float prop_off = road_half_w + 0.65f;
                    const float px = road_pt.x - face_x * prop_off;
                    const float pz = road_pt.z - face_z * prop_off;
                    const float py = sample_hf(in_hf, heights, px, pz);
                    const char* prop_kind = (attempt % 3 == 0) ? "bench" : ((attempt % 3 == 1) ? "streetlamp" : "trash_bin");
                    city->street_props.push_back({prop_kind, {px, py, pz}, b.yaw_rad});
                }

                city->parcels.push_back(std::move(parcel));
                ++next_bldg_id;
                city->buildings.push_back(std::move(b));
                placed.push_back(std::move(fp));
            };

            // 4a. Pass A0: Exact Wall-to-Wall Haussmann Polygonal Subdivision (mitered non-90 deg corners, zero gaps!)
            std::unordered_set<uint32_t> polygonal_blocks;
            // Lot depth always leaves room for the 2-bay BSP proxy of the interior solver.
            const float lot_depth = std::max(11.2f, grid_unit * 2.0f + 0.4f);
            for (std::size_t blk_i = 0; blk_i < city->blocks.size(); ++blk_i) {
                const auto& blk = city->blocks[blk_i];
                if (blk.is_park || blk.polygon.size() < 3 || blk.area_m2 < 1800.0f) continue;
                if (blk.zone != BuildingZone::Historic && blk.zone != BuildingZone::Commercial) continue;
                if (city->buildings.size() >= max_bldgs) break;

                // The facade line follows the real border (carriageway + sidewalk, curvature included) of the road
                // on each block edge.
                const std::size_t bn = blk.polygon.size();
                std::vector<float> ring_d(bn, 5.8f);
                if (blk_i < block_edge_clearance.size() && block_edge_clearance[blk_i].size() == bn) {
                    for (std::size_t e = 0; e < bn; ++e) ring_d[e] = std::max(5.8f, block_edge_clearance[blk_i][e] + 0.3f);
                }
                auto outer_ring = inset_polygon_per_edge(blk.polygon, ring_d);
                if (outer_ring.size() != bn) continue;
                auto inner_ring = inset_polygon_straight_skeleton(outer_ring, lot_depth);
                if (inner_ring.size() != outer_ring.size()) continue;

                const std::size_t m = outer_ring.size();
                uint32_t placed_in_blk = 0;
                for (std::size_t i = 0; i < m && city->buildings.size() < max_bldgs; ++i) {
                    const Vec3f& o0 = outer_ring[i];
                    const Vec3f& o1 = outer_ring[(i + 1) % m];
                    const Vec3f& i0 = inner_ring[i];
                    const Vec3f& i1 = inner_ring[(i + 1) % m];
                    const float olen = std::sqrt((o1.x - o0.x) * (o1.x - o0.x) + (o1.z - o0.z) * (o1.z - o0.z));
                    const float ilen = std::sqrt((i1.x - i0.x) * (i1.x - i0.x) + (i1.z - i0.z) * (i1.z - i0.z));
                    if (olen < 10.0f || ilen < 4.0f) continue;

                    const int segs = std::clamp(static_cast<int>(std::round(olen / 19.0f)), 1, 5);
                    for (int s = 0; s < segs && city->buildings.size() < max_bldgs; ++s) {
                        const float t0 = static_cast<float>(s) / static_cast<float>(segs);
                        const float t1 = static_cast<float>(s + 1) / static_cast<float>(segs);
                        Vec3f oa{o0.x + (o1.x - o0.x) * t0, blk.target_elevation, o0.z + (o1.z - o0.z) * t0};
                        Vec3f ob{o0.x + (o1.x - o0.x) * t1, blk.target_elevation, o0.z + (o1.z - o0.z) * t1};
                        Vec3f ib{i0.x + (i1.x - i0.x) * t1, blk.target_elevation, i0.z + (i1.z - i0.z) * t1};
                        Vec3f ia{i0.x + (i1.x - i0.x) * t0, blk.target_elevation, i0.z + (i1.z - i0.z) * t0};
                        // CCW ring whose edge 0 is always the street edge (city.to_mesh pierces the door there)
                        std::vector<Vec3f> poly = {oa, ob, ib, ia};
                        if (signed_area_xz(poly) < 0.0f) poly = {ob, oa, ia, ib};
                        const float p_area = std::abs(signed_area_xz(poly));
                        if (p_area < 55.0f) continue;

                        const float qcx = (oa.x + ob.x + ib.x + ia.x) * 0.25f;
                        const float qcz = (oa.z + ob.z + ib.z + ia.z) * 0.25f;
                        if (qcx < 10.0f || qcx > in_hf.world_size_x - 10.0f || qcz < 10.0f || qcz > in_hf.world_size_z - 10.0f) continue;
                        if (water_mask && sample_hf(in_hf, *water_mask, qcx, qcz) > 0.08f) continue;
                        if (road_mask && sample_hf(in_hf, *road_mask, qcx, qcz) > 0.28f) continue;
                        if (sample_hf(in_hf, park_mask, qcx, qcz) > 0.35f) continue;

                        // Compute street-facing orientation from edge (oa -> ob)
                        const float fdx = ob.x - oa.x, fdz = ob.z - oa.z;
                        const float flen = std::max(1e-4f, std::sqrt(fdx * fdx + fdz * fdz));
                        // Outward street normal for CCW polygon edge oa->ob is (fdz/flen, -fdx/flen)
                        float face_x = fdz / flen, face_z = -fdx / flen;
                        if ((blk.centroid.x - qcx) * (-face_x) + (blk.centroid.z - qcz) * (-face_z) < 0.0f) {
                            face_x = -face_x; face_z = -face_z;
                        }

                        // The whole footprint (not only its centroid) must stay off roads and out of the water:
                        // probe 1.5 m inside the street facade and inside the courtyard edge.
                        bool blocked = false;
                        const float street_t[5] = {0.08f, 0.3f, 0.5f, 0.7f, 0.92f};
                        const float court_t[3] = {0.1f, 0.5f, 0.9f};
                        for (int pi = 0; pi < 8 && !blocked; ++pi) {
                            float px = 0.0f, pz = 0.0f;
                            if (pi < 5) {
                                px = oa.x + (ob.x - oa.x) * street_t[pi] - face_x * 1.5f;
                                pz = oa.z + (ob.z - oa.z) * street_t[pi] - face_z * 1.5f;
                            } else {
                                px = ia.x + (ib.x - ia.x) * court_t[pi - 5] + face_x * 1.5f;
                                pz = ia.z + (ib.z - ia.z) * court_t[pi - 5] + face_z * 1.5f;
                            }
                            if (px < 2.0f || px > in_hf.world_size_x - 2.0f || pz < 2.0f || pz > in_hf.world_size_z - 2.0f) blocked = true;
                            else if (road_mask && sample_hf_bilinear(in_hf, *road_mask, px, pz) > 0.5f) blocked = true;
                            else if (water_mask && sample_hf_bilinear(in_hf, *water_mask, px, pz) > 0.5f) blocked = true;
                        }
                        if (blocked) continue;

                        ++attempt;
                        const float r3 = hash_unit_f32(seed, attempt, 3u);
                        BuildingSpec b;
                        b.id = next_bldg_id;
                        b.zone = blk.zone;
                        b.district_id = blk.district_id;
                        b.block_id = blk.id;
                        b.is_corner = (s == 0 || s + 1 == segs);
                        b.shape = BuildingFootprintShape::Polygonal;
                        b.roof_style = (blk.zone == BuildingZone::Historic) ? RoofStyle::Mansard : RoofStyle::Hip;
                        b.has_balconies = (blk.zone == BuildingZone::Historic);
                        b.has_ground_arcades = true;
                        b.has_dormers = (blk.zone == BuildingZone::Historic);
                        b.has_corner_turret = (blk.zone == BuildingZone::Historic && b.is_corner && (attempt % 2u == 0u));
                        b.floor_height_m = floor_h;
                        b.floors = (blk.zone == BuildingZone::Historic)
                                 ? (4u + static_cast<uint32_t>(r3 * 2.2f))
                                 : (3u + static_cast<uint32_t>(r3 * 2.8f));
                        // Rectangular BSP proxy of the interior: it must fit inside the lot, so its frontage is
                        // limited by the shorter (courtyard) edge and its depth by the lot depth.
                        const float court_len = std::sqrt((ib.x - ia.x) * (ib.x - ia.x) + (ib.z - ia.z) * (ib.z - ia.z));
                        b.width_m = std::max(grid_unit * 2.0f, std::floor(std::min(flen, court_len) / grid_unit) * grid_unit);
                        b.depth_m = std::max(grid_unit * 2.0f, std::floor((lot_depth - 0.4f) / grid_unit) * grid_unit);
                        b.yaw_rad = std::atan2(-face_x, face_z);
                        // The proxy sits right behind the street facade so the lobby is behind the real door.
                        float cx = (oa.x + ob.x) * 0.5f - face_x * (b.depth_m * 0.5f + 0.05f);
                        float cz = (oa.z + ob.z) * 0.5f - face_z * (b.depth_m * 0.5f + 0.05f);
                        if (!point_in_poly_xz(cx, cz, poly)) {
                            cx = qcx;
                            cz = qcz;
                        }
                        const float cy = sample_hf(in_hf, heights, cx, cz);
                        b.center = {cx, cy, cz};
                        for (auto& pv : poly) pv.y = cy;
                        b.footprint_polygon = poly;

                        CityParcel parcel;
                        parcel.id = next_parcel_id++;
                        parcel.block_id = blk.id;
                        parcel.district_id = blk.district_id;
                        parcel.zone = blk.zone;
                        parcel.center = b.center;
                        parcel.yaw_rad = b.yaw_rad;
                        parcel.width_m = flen;
                        parcel.depth_m = lot_depth;
                        parcel.is_corner = b.is_corner;
                        parcel.has_courtyard = true;
                        parcel.polygon = poly;
                        b.parcel_id = parcel.id;

                        build_coherent_building(b, grid_unit, seed, city->window_partition_conflicts);
                        // Entrance on the real door, rooms clipped to the exact non-90 deg parcel (Sutherland-Hodgman),
                        // interior pieces outside the footprint dropped.
                        fit_interior_to_polygon(b);
                        // Rasterize exact polygon into bldg_mask
                        stamp_polygon_mask(poly, true);

                        // Streetlamp/bench right on the sidewalk in front of the street facade
                        const float prop_x = (oa.x + ob.x) * 0.5f + face_x * 1.4f;
                        const float prop_z = (oa.z + ob.z) * 0.5f + face_z * 1.4f;
                        const float prop_y = sample_hf(in_hf, heights, prop_x, prop_z);
                        const char* prop_kind = (attempt % 3 == 0) ? "bench" : ((attempt % 3 == 1) ? "streetlamp" : "trash_bin");
                        city->street_props.push_back({prop_kind, {prop_x, prop_y, prop_z}, b.yaw_rad});

                        // Lots of one ring share their side walls by construction, so no overlap test is needed here;
                        // the footprint is registered for the later passes.
                        placed.push_back(make_footprint(b));
                        city->parcels.push_back(std::move(parcel));
                        ++next_bldg_id;
                        city->buildings.push_back(std::move(b));
                        ++placed_in_blk;
                    }
                }
                if (placed_in_blk >= 3u) polygonal_blocks.insert(blk.id);
            }

            // 4. Pass A: OBB Perimeter Parcel Subdivision inside remaining closed City Blocks
            for (std::size_t blk_i = 0; blk_i < city->blocks.size(); ++blk_i) {
                const auto& blk = city->blocks[blk_i];
                if (blk.is_park || blk.polygon.size() < 3 || polygonal_blocks.count(blk.id)) continue;
                const bool has_clearance = blk_i < block_edge_clearance.size() &&
                                           block_edge_clearance[blk_i].size() == blk.polygon.size();
                const float blk_spacing = (blk.zone == BuildingZone::Downtown || blk.zone == BuildingZone::Historic)
                                        ? std::min(lot_spacing, 15.5f)
                                        : ((blk.zone == BuildingZone::Industrial) ? std::max(lot_spacing, 26.0f) : lot_spacing);
                const std::size_t m = blk.polygon.size();
                for (std::size_t i = 0; i < m && city->buildings.size() < max_bldgs; ++i) {
                    const Vec3f& p0 = blk.polygon[i];
                    const Vec3f& p1 = blk.polygon[(i + 1) % m];
                    const float dx = p1.x - p0.x, dz = p1.z - p0.z;
                    const float elen = std::sqrt(dx * dx + dz * dz);
                    if (elen < 14.0f) continue;
                    const float tx = dx / elen, tz = dz / elen;
                    // For CCW polygon in XZ (positive signed area), outward normal facing street is (tz, -tx)
                    float face_x = tz, face_z = -tx;
                    // Verify inward direction points toward block centroid!
                    const Vec3f mid{(p0.x + p1.x) * 0.5f, (p0.y + p1.y) * 0.5f, (p0.z + p1.z) * 0.5f};
                    if ((blk.centroid.x - mid.x) * (-face_x) + (blk.centroid.z - mid.z) * (-face_z) < 0.0f) {
                        face_x = -face_x; face_z = -face_z;
                    }

                    // Real road border of this block edge (never less than the nominal 6.2 m street half-width)
                    const float edge_half_w = has_clearance ? std::max(6.2f, block_edge_clearance[blk_i][i]) : 6.2f;
                    const int slots = std::max(1, static_cast<int>(elen / blk_spacing));
                    for (int si = 0; si < slots && city->buildings.size() < max_bldgs; ++si) {
                        const float t = (static_cast<float>(si) + 0.5f) / static_cast<float>(slots);
                        const Vec3f rpt{p0.x + dx * t, p0.y + (p1.y - p0.y) * t, p0.z + dz * t};
                        const bool is_corner = (si == 0 || si + 1 == slots);
                        try_place_parcel_building(rpt, face_x, face_z, edge_half_w, blk.zone, blk.district_id, blk.id, is_corner);
                    }
                }
            }

            // 4b. Pass A2: Interior Block Infill + Green Courtyard Gardens (eliminates hollow grey block centers!)
            for (const auto& blk : city->blocks) {
                if (blk.is_park || blk.polygon.size() < 3 || blk.area_m2 < 2000.0f) continue;
                const std::size_t m = blk.polygon.size();
                // Compute primary edge direction so interior infill aligns with the block's street grid
                const Vec3f& e0 = blk.polygon[0];
                const Vec3f& e1 = blk.polygon[1];
                float edx = e1.x - e0.x, edz = e1.z - e0.z;
                const float el = std::max(1e-4f, std::sqrt(edx * edx + edz * edz));
                const float f_x = edz / el, f_z = -edx / el;

                // Try interior infill ring halfway between block centroid and perimeter edges
                for (std::size_t i = 0; i < m && city->buildings.size() < max_bldgs; ++i) {
                    const Vec3f& p0 = blk.polygon[i];
                    const Vec3f& p1 = blk.polygon[(i + 1) % m];
                    const float mx = (p0.x + p1.x) * 0.5f;
                    const float mz = (p0.z + p1.z) * 0.5f;
                    const float ix = blk.centroid.x + (mx - blk.centroid.x) * 0.48f;
                    const float iz = blk.centroid.z + (mz - blk.centroid.z) * 0.48f;
                    if (!point_in_poly_xz(ix, iz, blk.polygon)) continue;
                    const float ndx = mx - blk.centroid.x, ndz = mz - blk.centroid.z;
                    const float nl = std::max(1e-4f, std::sqrt(ndx * ndx + ndz * ndz));
                    const float fx = ndx / nl, fz = ndz / nl;
                    // Offset forward along facing normal so try_place_parcel_building centers building at (ix, iz)
                    const Vec3f rpt{ix + fx * (setback + 6.5f), blk.centroid.y, iz + fz * (setback + 6.5f)};
                    try_place_parcel_building(rpt, fx, fz, 0.0f, blk.zone, blk.district_id, blk.id, false);
                }

                // In Downtown / Industrial / large Commercial blocks, also try a central infill tower/hall
                if ((blk.zone == BuildingZone::Downtown || blk.zone == BuildingZone::Industrial || blk.area_m2 > 5500.0f) &&
                    city->buildings.size() < max_bldgs) {
                    const Vec3f rpt{blk.centroid.x + f_x * (setback + 6.5f), blk.centroid.y, blk.centroid.z + f_z * (setback + 6.5f)};
                    try_place_parcel_building(rpt, f_x, f_z, 0.0f, blk.zone, blk.district_id, blk.id, false);
                }

                // Stamp a green European courtyard garden in any remaining open center of large urban blocks!
                if (blk.zone != BuildingZone::Industrial && blk.area_m2 >= 2600.0f) {
                    const float g_rad = std::clamp(std::sqrt(blk.area_m2) * 0.22f, 9.0f, 20.0f);
                    const int32_t x0 = std::max(0, static_cast<int32_t>(std::floor((blk.centroid.x - g_rad) / cell_x)));
                    const int32_t x1 = std::min(static_cast<int32_t>(in_hf.width) - 1, static_cast<int32_t>(std::ceil((blk.centroid.x + g_rad) / cell_x)));
                    const int32_t z0 = std::max(0, static_cast<int32_t>(std::floor((blk.centroid.z - g_rad) / cell_z)));
                    const int32_t z1 = std::min(static_cast<int32_t>(in_hf.height) - 1, static_cast<int32_t>(std::ceil((blk.centroid.z + g_rad) / cell_z)));
                    for (int32_t gz = z0; gz <= z1; ++gz) {
                        const float wz = static_cast<float>(gz) * cell_z;
                        for (int32_t gx = x0; gx <= x1; ++gx) {
                            const float wx = static_cast<float>(gx) * cell_x;
                            const float dx = wx - blk.centroid.x, dz = wz - blk.centroid.z;
                            const float d = std::sqrt(dx * dx + dz * dz);
                            if (d > g_rad) continue;
                            const std::size_t gidx = static_cast<std::size_t>(gz) * in_hf.width + static_cast<std::size_t>(gx);
                            if (bldg_mask[gidx] > 0.05f) continue;
                            if (road_mask && (*road_mask)[gidx] > 0.05f) continue;
                            if (!point_in_poly_xz(wx, wz, blk.polygon)) continue;
                            // Keep a clean stone perimeter around nearby buildings
                            bool near_bldg = false;
                            for (const auto& b : city->buildings) {
                                if (b.block_id != blk.id) continue;
                                const float bx = wx - b.center.x, bz = wz - b.center.z;
                                const float br = std::max(b.width_m, b.depth_m) * 0.58f + 2.5f;
                                if (bx * bx + bz * bz < br * br) { near_bldg = true; break; }
                            }
                            if (near_bldg) continue;
                            const float fall = std::clamp(1.0f - (d / g_rad) * 0.65f, 0.35f, 1.0f);
                            park_mask[gidx] = std::max(park_mask[gidx], fall * 0.85f);
                            urban_mask[gidx] = std::min(urban_mask[gidx], 0.12f);
                        }
                    }
                }
            }

            // 5. Pass B: Outer Suburban / Arterial Road Frontage Fill (for roads outside closed blocks)
            for (const auto& edge : net.edges) {
                if (edge.is_bridge || edge.is_elevated || edge.is_tunnel ||
                    edge.road_class == RoadClass::River || edge.road_class == RoadClass::Rail ||
                    edge.samples.size() < 2) continue;
                const float edge_len = edge.compute_length();
                if (edge_len < lot_spacing * 0.9f) continue;

                const int slots = std::max(1, static_cast<int>(edge_len / lot_spacing));
                for (int si = 0; si < slots && city->buildings.size() < max_bldgs; ++si) {
                    const float t = (static_cast<float>(si) + 0.5f) / static_cast<float>(slots);
                    const std::size_t seg_idx = std::min<std::size_t>(
                        static_cast<std::size_t>(t * static_cast<float>(edge.samples.size() - 1)),
                        edge.samples.size() - 2);
                    const Vec3f& p0 = edge.samples[seg_idx];
                    const Vec3f& p1 = edge.samples[seg_idx + 1];
                    const Vec3f road_pt = (p0 + p1) * 0.5f;
                    const float dx = p1.x - p0.x, dz = p1.z - p0.z;
                    const float len = std::sqrt(dx * dx + dz * dz);
                    if (len < 1e-4f) continue;
                    const float nx = -dz / len, nz = dx / len;

                    for (int side : {-1, 1}) {
                        const float face_x = -nx * static_cast<float>(side);
                        const float face_z = -nz * static_cast<float>(side);
                        const auto& dist = classify_district(city->districts, road_pt.x - face_x * 16.0f, road_pt.z - face_z * 16.0f);
                        try_place_parcel_building(road_pt, face_x, face_z, edge.total_width() * 0.5f,
                                                  dist.zone, dist.id, 0u, (si == 0 || si + 1 == slots));
                    }
                }
            }

            // Promotions change floors / footprint / shape after the building was solved, so everything derived
            // (placements, floorplans, openings, entrance, parcel, overlap footprint) is regenerated afterwards.
            auto rebuild_building = [&](BuildingSpec& b) {
                b.placements.clear();
                b.floorplans.clear();
                b.exterior_openings.clear();
                build_coherent_building(b, grid_unit, seed, city->window_partition_conflicts);
                if (b.shape == BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 3) fit_interior_to_polygon(b);
            };
            auto sync_parcel = [&](const BuildingSpec& b) {
                if (b.parcel_id == 0u || b.parcel_id > city->parcels.size()) return;
                CityParcel& parcel = city->parcels[b.parcel_id - 1u];
                if (parcel.id != b.parcel_id) return;
                parcel.center = b.center;
                if (b.shape == BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 3) return;
                parcel.width_m = b.width_m + 2.0f;
                parcel.depth_m = b.depth_m + 2.0f;
                parcel.polygon.clear();
                parcel.has_courtyard = (b.shape == BuildingFootprintShape::UShapeCourtyard);
            };
            // Same grid snapping as build_coherent_building
            auto snap_dim = [&](float v) -> float {
                return static_cast<float>(std::max(2, static_cast<int>(std::round(v / grid_unit)))) * grid_unit;
            };

            // Crown #1 tallest Downtown tower as the city's official Landmark!
            BuildingSpec* tallest = nullptr;
            for (auto& b : city->buildings) {
                if (b.zone == BuildingZone::Downtown && (!tallest || b.floors > tallest->floors)) {
                    tallest = &b;
                }
            }
            if (tallest) {
                const std::size_t ti = static_cast<std::size_t>(tallest - city->buildings.data());
                tallest->is_landmark = true;
                tallest->floors = std::max(tallest->floors + 4u, 18u);
                // SteppedTower never extends past the main rectangle, so the footprint can only shrink here.
                tallest->shape = BuildingFootprintShape::SteppedTower;
                rebuild_building(*tallest);
                placed[ti] = make_footprint(*tallest);
                sync_parcel(*tallest);
            }

            // 6. Iconic Civic Monuments & Landmarks (Cathedral, Grand Train Station, Sports Stadium, Crane Construction Site!)
            // A civic footprint only grows when the enlarged building still clears roads, water, parks and its
            // neighbours; otherwise the building keeps its original size.
            uint32_t civic_count = 0;
            auto promote_civic = [&](CivicLandmarkKind kind, BuildingSpec* target, float min_w, float min_d, uint32_t floors_v) {
                if (!target) return;
                const std::size_t ti = static_cast<std::size_t>(target - city->buildings.data());
                const float base_w = snap_dim(target->width_m);
                const float base_d = snap_dim(target->depth_m);
                const float want_w = snap_dim(std::max(target->width_m, min_w));
                const float want_d = snap_dim(std::max(target->depth_m, min_d));

                BuildingSpec cand = *target;
                cand.civic_kind = kind;
                cand.is_landmark = true;
                cand.shape = BuildingFootprintShape::Rectangular;
                cand.footprint_polygon.clear();
                cand.floors = floors_v;

                // Full civic footprint first, then one axis only; the original size is kept when nothing larger fits.
                const float tries[3][2] = {{want_w, want_d}, {want_w, base_d}, {base_w, want_d}};
                float fit_w = base_w, fit_d = base_d;
                for (const auto& dims : tries) {
                    if (dims[0] <= base_w + 1e-3f && dims[1] <= base_d + 1e-3f) continue; // Not a growth
                    cand.width_m = dims[0];
                    cand.depth_m = dims[1];
                    // Grow away from the street so the facade keeps its setback (local +Z faces the street).
                    cand.center = target->local_to_world({0.0f, 0.0f, -(dims[1] - base_d) * 0.5f});
                    cand.center.y = target->center.y;
                    if (!footprint_invalid(cand, false) && !overlaps_existing(make_footprint(cand), ti)) {
                        fit_w = dims[0];
                        fit_d = dims[1];
                        break;
                    }
                }
                cand.width_m = fit_w;
                cand.depth_m = fit_d;
                cand.center = target->local_to_world({0.0f, 0.0f, -(fit_d - base_d) * 0.5f});
                cand.center.y = target->center.y;

                rebuild_building(cand);
                *target = std::move(cand);
                placed[ti] = make_footprint(*target);
                sync_parcel(*target);
                ++civic_count;
            };

            // 6a. Gothic Cathedral / City Hall in Historic or Downtown district
            // (wall-to-wall polygonal lots are only converted when no free-standing candidate exists)
            BuildingSpec* best_cath = nullptr;
            for (int pass = 0; pass < 2 && !best_cath; ++pass) {
                for (auto& b : city->buildings) {
                    if (pass == 0 && b.shape == BuildingFootprintShape::Polygonal) continue;
                    if (!b.is_landmark && b.civic_kind == CivicLandmarkKind::None &&
                        (b.zone == BuildingZone::Historic || b.zone == BuildingZone::Downtown)) {
                        if (!best_cath || b.width_m * b.depth_m > best_cath->width_m * best_cath->depth_m) best_cath = &b;
                    }
                }
            }
            promote_civic(CivicLandmarkKind::Cathedral, best_cath, 18.0f, 24.0f, 6u);

            // 6b. Grand Railway Terminal anchored closest to upstream rail_station_x/z (from roads.generate_rail_and_quays)!
            const auto it_rx = inputs[0].metadata.find("rail_station_x");
            const auto it_rz = inputs[0].metadata.find("rail_station_z");
            float st_x = city_center.x, st_z = city_center.z + 180.0f;
            if (it_rx != inputs[0].metadata.end() && it_rz != inputs[0].metadata.end()) {
                try {
                    const float rx = std::stof(it_rx->second);
                    const float rz = std::stof(it_rz->second);
                    if (std::isfinite(rx) && std::isfinite(rz)) {
                        st_x = rx;
                        st_z = rz;
                    }
                } catch (...) {}
            }
            BuildingSpec* best_station = nullptr;
            for (int pass = 0; pass < 2 && !best_station; ++pass) {
                float best_st_d = 1e9f;
                for (auto& b : city->buildings) {
                    if (pass == 0 && b.shape == BuildingFootprintShape::Polygonal) continue;
                    if (b.is_landmark || b.civic_kind != CivicLandmarkKind::None) continue;
                    const float dx = b.center.x - st_x, dz = b.center.z - st_z;
                    const float d = std::sqrt(dx * dx + dz * dz);
                    if (d < best_st_d) { best_st_d = d; best_station = &b; }
                }
            }
            promote_civic(CivicLandmarkKind::TrainStation, best_station, 24.0f, 16.0f, 3u);

            // 6c. Open-Air Floodlit Sports Stadium in outer Commercial/Industrial ring
            BuildingSpec* best_stadium = nullptr;
            for (int pass = 0; pass < 2 && !best_stadium; ++pass) {
                for (auto& b : city->buildings) {
                    if (pass == 0 && b.shape == BuildingFootprintShape::Polygonal) continue;
                    if (b.is_landmark || b.civic_kind != CivicLandmarkKind::None) continue;
                    if (b.zone == BuildingZone::Industrial || b.zone == BuildingZone::Commercial) {
                        const float dx = b.center.x - city_center.x, dz = b.center.z - city_center.z;
                        if (dx * dx + dz * dz > 110.0f * 110.0f) {
                            if (!best_stadium || b.width_m * b.depth_m > best_stadium->width_m * best_stadium->depth_m) best_stadium = &b;
                        }
                    }
                }
            }
            promote_civic(CivicLandmarkKind::Stadium, best_stadium, 28.0f, 22.0f, 3u);

            // 6d. Active High-Rise Construction Site with towering 3D Yellow Tower Crane in Downtown/Commercial
            BuildingSpec* best_crane = nullptr;
            for (int pass = 0; pass < 2 && !best_crane; ++pass) {
                for (auto& b : city->buildings) {
                    if (pass == 0 && b.shape == BuildingFootprintShape::Polygonal) continue;
                    if (b.is_landmark || b.civic_kind != CivicLandmarkKind::None) continue;
                    if (b.zone == BuildingZone::Downtown || b.zone == BuildingZone::Commercial) {
                        best_crane = &b;
                        break;
                    }
                }
            }
            promote_civic(CivicLandmarkKind::ConstructionSite, best_crane, 16.0f, 16.0f, 6u);

            // building_mask must describe the final footprints (promotions may have moved / resized / reshaped some).
            std::fill(bldg_mask.begin(), bldg_mask.end(), 0.0f);
            for (const auto& b : city->buildings) stamp_building_mask(b, false);

            // 7. Waterfront Stone Quays & Timber Marina Piers extending into lakes/rivers!
            if (water_mask) {
                const uint32_t W = in_hf.width, H = in_hf.height;
                std::vector<Vec3f> pier_anchors;
                for (uint32_t gy = 6; gy + 6 < H; gy += 6) {
                    for (uint32_t gx = 6; gx + 6 < W; gx += 6) {
                        const std::size_t idx = static_cast<std::size_t>(gy) * W + gx;
                        if ((*water_mask)[idx] > 0.08f) continue; // Must start on dry bank!
                        // Check if water lies ~12m away in one of 4 cardinal directions
                        const int dirs[4][2] = {{4, 0}, {-4, 0}, {0, 4}, {0, -4}};
                        for (const auto& d : dirs) {
                            const uint32_t nx = static_cast<uint32_t>(static_cast<int>(gx) + d[0]);
                            const uint32_t ny = static_cast<uint32_t>(static_cast<int>(gy) + d[1]);
                            if ((*water_mask)[static_cast<std::size_t>(ny) * W + nx] > 0.35f) {
                                const float wx = static_cast<float>(gx) * cell_x;
                                const float wz = static_cast<float>(gy) * cell_z;
                                const float dc2 = (wx - city_center.x) * (wx - city_center.x) + (wz - city_center.z) * (wz - city_center.z);
                                if (dc2 > 420.0f * 420.0f) continue;
                                bool far_enough = true;
                                for (const auto& pa : pier_anchors) {
                                    if ((wx - pa.x) * (wx - pa.x) + (wz - pa.z) * (wz - pa.z) < 42.0f * 42.0f) { far_enough = false; break; }
                                }
                                if (!far_enough) continue;
                                const float dir_x = static_cast<float>(d[0]) * 0.25f;
                                const float dir_z = static_cast<float>(d[1]) * 0.25f;
                                const float py = heights[idx] + 1.2f;
                                WaterfrontPier pier;
                                pier.start = {wx, py, wz};
                                pier.end = {wx + dir_x * 22.0f, py, wz + dir_z * 22.0f};
                                pier.width_m = 5.2f;
                                pier.has_lighthouse = pier_anchors.empty();
                                city->waterfront_piers.push_back(pier);
                                pier_anchors.push_back(pier.start);
                                break;
                            }
                        }
                        if (city->waterfront_piers.size() >= 4u) break;
                    }
                    if (city->waterfront_piers.size() >= 4u) break;
                }
            }

            auto hf = std::make_shared<Heightfield>(in_hf);
            hf->set_layer("height", std::move(heights));
            hf->set_layer("building_mask", std::move(bldg_mask));
            hf->set_layer("urban_mask", std::move(urban_mask));
            hf->set_layer("park_mask", std::move(park_mask));

            res.output = inputs[0];
            res.output.heightfield = std::move(hf);
            res.output.city = std::move(city);
            res.output.metadata["city_districts"] = std::to_string(res.output.city->districts.size());
            res.output.metadata["city_blocks"] = std::to_string(res.output.city->blocks.size());
            res.output.metadata["city_parcels"] = std::to_string(res.output.city->parcels.size());
            res.output.metadata["city_civic_landmarks"] = std::to_string(civic_count);
            res.output.metadata["city_waterfront_piers"] = std::to_string(res.output.city->waterfront_piers.size());
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. city.to_mesh (Exports REAL CGA Building Shapes + Pierced 3D Walkable Openings + Interior Partitions/Stairs/Furniture)
    registry.register_op({
        "city.to_mesh",
        "City",
        "Synthesizes a 3D PolyMesh of all buildings (foundations, polygonal/L/U/Cylindrical/Industrial CGA masses, physically pierced 3D door & window openings, roofs, interior partitions, stairs, furniture) for MeshShade/Unreal.",
        1,
        1,
        {
            {"include_interiors", "Include Interiors", "Generate interior partitions, stairs, and furniture geometry", true},
            {"pierce_openings", "Pierce 3D Openings", "Physically carve walkable 3D doors and window apertures into facade walls", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "city.to_mesh requires a CityLayout on input 0";
                return res;
            }
            const bool include_int = param_bool(node, "include_interiors", true);
            const bool pierce_op = param_bool(node, "pierce_openings", true);

            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto uvs = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            for (const auto& b : inputs[0].city->buildings) {
                if (b.shape == BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 3) {
                    append_polygonal_building_mesh(*pos, *nrm, *uvs, *idx, b, pierce_op);
                } else {
                    const float h = static_cast<float>(b.floors) * b.floor_height_m;
                    // Foundation plinth adapted to slope
                    append_oriented_box(*pos, *nrm, *uvs, *idx,
                                        {b.center.x, b.center.y - b.foundation_depth_m * 0.5f, b.center.z},
                                        b.yaw_rad, b.width_m + 0.3f, b.foundation_depth_m, b.depth_m + 0.3f);

                    // Emit real CGA architectural wings & setbacks directly in PolyMesh!
                    if (b.shape == BuildingFootprintShape::LShape) {
                        const float wh = h * 0.72f;
                        const Vec3f wp = b.local_to_world({b.width_m * 0.35f, wh * 0.5f, -b.depth_m * 0.22f});
                        append_oriented_box(*pos, *nrm, *uvs, *idx, wp, b.yaw_rad, b.width_m * 0.52f, wh, b.depth_m * 0.65f);
                    } else if (b.shape == BuildingFootprintShape::UShapeCourtyard) {
                        const float wh = h * 0.88f;
                        const Vec3f wl = b.local_to_world({-b.width_m * 0.34f, wh * 0.5f, -b.depth_m * 0.42f});
                        const Vec3f wr = b.local_to_world({ b.width_m * 0.34f, wh * 0.5f, -b.depth_m * 0.42f});
                        append_oriented_box(*pos, *nrm, *uvs, *idx, wl, b.yaw_rad, b.width_m * 0.32f, wh, b.depth_m * 0.45f);
                        append_oriented_box(*pos, *nrm, *uvs, *idx, wr, b.yaw_rad, b.width_m * 0.32f, wh, b.depth_m * 0.45f);
                    }
                }

                for (const auto& pl : b.placements) {
                    if (b.shape == BuildingFootprintShape::Polygonal && !pl.is_interior) continue;
                    if (pl.is_interior && !include_int) continue;
                    if (pierce_op && !pl.is_interior && (pl.piece_id == "wall_door" || pl.piece_id == "wall_window")) {
                        // Physically split wall bay into left jamb + right jamb + lintel (+ sill for windows) for 100% walkable openings!
                        const bool is_door = (pl.piece_id == "wall_door");
                        const float bw = pl.scale.x, bh = pl.scale.y, bd = pl.scale.z;
                        const float jamb_w = bw * 0.24f;
                        const float open_w = bw - 2.0f * jamb_w;
                        const float c = std::cos(pl.yaw_rad), s = std::sin(pl.yaw_rad);
                        // Same convention as BuildingSpec::local_to_world / append_oriented_box: local +X -> (cos, +sin)
                        auto off_p = [&](float lx, float ly) -> Vec3f {
                            return {pl.world_pos.x + lx * c, pl.world_pos.y + ly, pl.world_pos.z + lx * s};
                        };
                        append_oriented_box(*pos, *nrm, *uvs, *idx, off_p(-(bw * 0.5f - jamb_w * 0.5f), bh * 0.5f), pl.yaw_rad, jamb_w, bh, bd);
                        append_oriented_box(*pos, *nrm, *uvs, *idx, off_p( (bw * 0.5f - jamb_w * 0.5f), bh * 0.5f), pl.yaw_rad, jamb_w, bh, bd);
                        const float lintel_h = bh * 0.22f;
                        append_oriented_box(*pos, *nrm, *uvs, *idx, off_p(0.0f, bh - lintel_h * 0.5f), pl.yaw_rad, open_w, lintel_h, bd);
                        if (!is_door) {
                            const float sill_h = bh * 0.28f;
                            append_oriented_box(*pos, *nrm, *uvs, *idx, off_p(0.0f, sill_h * 0.5f), pl.yaw_rad, open_w, sill_h, bd);
                        }
                    } else {
                        const Vec3f center_y{pl.world_pos.x, pl.world_pos.y + pl.scale.y * 0.5f, pl.world_pos.z};
                        append_oriented_box(*pos, *nrm, *uvs, *idx,
                                            center_y, pl.yaw_rad, pl.scale.x, pl.scale.y, pl.scale.z);
                    }
                }

                if (include_int) {
                    for (const auto& fp : b.floorplans) {
                        const float fy = static_cast<float>(fp.floor_index) * b.floor_height_m;
                        for (const auto& room : fp.rooms) {
                            for (const auto& furn : room.furniture) {
                                const Vec3f wp = b.local_to_world({furn.local_pos.x, fy + furn.local_pos.y + furn.size.y * 0.5f, furn.local_pos.z});
                                append_oriented_box(*pos, *nrm, *uvs, *idx,
                                                    wp, b.yaw_rad + furn.local_yaw,
                                                    furn.size.x, furn.size.y, furn.size.z);
                            }
                        }
                    }
                }
            }

            auto mesh = std::make_shared<PolyMesh>();
            mesh->positions = pos;
            mesh->normals = nrm;
            mesh->uvs = uvs;
            mesh->indices = idx;
            mesh->material_name = "SeedxelCity";
            mesh->residency = BufferResidency::CpuOnly;

            res.output = inputs[0];
            res.output.mesh = std::move(mesh);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 3. city.assemble_modular_kit (External HD Modular Asset Pack Replacement: .glb/.fbx/.obj/.usda/.blend -> PolyMesh + UE5 InstanceSet)
    registry.register_op({
        "city.assemble_modular_kit",
        "City",
        "Replaces procedural building shells with user-supplied HD external modular meshes (.sxkit.json or folder of .glb/.fbx/.obj/.blend), auto-normalizing pivots/scales and outputting both a baked PolyMesh and UE5 HISM-ready InstanceSet.",
        1,
        1,
        {
            {"kit_path", "Kit Path (.sxkit.json or Dir)", "Path to a .sxkit.json manifest or directory of .glb/.fbx/.obj/.blend modular assets", std::string{}},
            {"max_buildings", "Max Assembled Buildings", "Cap baked PolyMesh assembly for memory safety (0 = all)", int64_t{64}},
            {"include_interiors", "Include Interiors", "Also assemble interior partitions/stairs when kit provides them", false},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "city.assemble_modular_kit requires a CityLayout on input 0";
                return res;
            }

            const std::string kit_path = param_str(node, "kit_path", "");
            const std::size_t max_b = static_cast<std::size_t>(std::max<int64_t>(0, param_i64(node, "max_buildings", 64)));
            const bool include_int = param_bool(node, "include_interiors", false);

            ModularKit kit;
            if (!kit_path.empty()) {
                std::error_code ec;
                std::string kerr;
                const bool is_dir = std::filesystem::is_directory(kit_path, ec);
                const bool ok = is_dir ? io::load_modular_kit_directory(kit_path, kit, &kerr)
                                       : io::load_modular_kit(kit_path, kit, true, &kerr);
                if (!ok) {
                    res.error = "Failed to load modular kit '" + kit_path + "': " + kerr;
                    return res;
                }
            } else if (inputs[0].modular_kit && !inputs[0].modular_kit->pieces.empty()) {
                kit = *inputs[0].modular_kit;
            } else {
                res.error = "city.assemble_modular_kit requires either 'kit_path' or an upstream ModularKit";
                return res;
            }

            // Precompute bounding boxes & normalized pivots for every loaded external HD mesh piece
            struct PieceRuntime {
                const ModularPieceDef* def = nullptr;
                Bounds3f bounds{};
                Vec3f size{1.0f, 1.0f, 1.0f};
                uint32_t proto_id = 0;
            };
            std::vector<PieceRuntime> runtimes;
            runtimes.reserve(kit.pieces.size());

            // The kit modules are appended to the upstream InstanceSet (foliage, rocks...) instead of replacing it.
            // Kit prototypes get ids after every upstream id and stratum 3 / category "modular_piece", so foliage
            // consumers (canopy tests, tree impostors, HISM canopy layers) can tell them apart from trees.
            auto inst_set = inputs[0].instances ? std::make_shared<InstanceSet>(*inputs[0].instances)
                                                : std::make_shared<InstanceSet>();
            {
                const std::size_t upstream_n = inst_set->positions.size();
                inst_set->normals.resize(upstream_n, Vec3f{0.0f, 1.0f, 0.0f});
                inst_set->yaw_radians.resize(upstream_n, 0.0f);
                inst_set->scales.resize(upstream_n, 1.0f);
                inst_set->prototype_ids.resize(upstream_n, 0u);
                inst_set->health.resize(upstream_n, 1.0f);
            }
            uint32_t next_proto_id = static_cast<uint32_t>(inst_set->prototypes.size());
            for (const auto& up : inst_set->prototypes) next_proto_id = std::max(next_proto_id, up.id + 1u);
            for (const uint32_t pid : inst_set->prototype_ids) next_proto_id = std::max(next_proto_id, pid + 1u);
            const std::size_t upstream_instances = inst_set->positions.size();

            for (const auto& p : kit.pieces) {
                if (!p.loaded_mesh || p.loaded_mesh->vertex_count() == 0 || p.loaded_mesh->triangle_count() == 0) continue;
                PieceRuntime rt;
                rt.def = &p;
                rt.bounds = p.loaded_mesh->compute_bounds();
                rt.size = {
                    std::max(0.15f, rt.bounds.max_pt.x - rt.bounds.min_pt.x),
                    std::max(0.15f, rt.bounds.max_pt.y - rt.bounds.min_pt.y),
                    std::max(0.15f, rt.bounds.max_pt.z - rt.bounds.min_pt.z),
                };
                rt.proto_id = next_proto_id++;

                InstancePrototype proto;
                proto.id = rt.proto_id;
                proto.name = p.id;
                proto.category = "modular_piece";
                proto.asset_path = p.glb_path;
                proto.footprint_radius = std::max(rt.size.x, rt.size.z) * 0.5f;
                proto.min_scale = 1.0f;
                proto.max_scale = 1.0f;
                proto.stratum = kModularPieceStratum;
                inst_set->prototypes.push_back(std::move(proto));
                runtimes.push_back(rt);
            }
            if (runtimes.empty()) {
                res.error = "ModularKit contains no loaded PolyMesh geometry";
                return res;
            }

            auto match_piece = [&](const std::string& role_id) -> const PieceRuntime* {
                for (const auto& rt : runtimes) {
                    if (rt.def->id == role_id) return &rt;
                }
                for (const auto& rt : runtimes) {
                    for (const auto& tag : rt.def->tags) {
                        if (tag == role_id) return &rt;
                    }
                }
                for (const auto& rt : runtimes) {
                    for (const auto& tag : rt.def->tags) {
                        if (tag == "wall_solid") return &rt;
                    }
                }
                return &runtimes.front();
            };

            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto uvs = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            auto append_piece_transformed = [&](const PieceRuntime& rt, const Vec3f& world_base,
                                                float yaw, float target_w, float target_h, float target_d) {
                const auto& m = *rt.def->loaded_mesh;
                const auto& mp = *m.positions;
                const auto& mi = *m.indices;
                const bool has_n = m.normals && m.normals->size() == mp.size();
                const bool has_uv = m.uvs && m.uvs->size() == mp.size();

                const float sx = target_w / rt.size.x;
                const float sy = target_h / rt.size.y;
                const float sz = target_d / rt.size.z;
                const float cx = (rt.bounds.min_pt.x + rt.bounds.max_pt.x) * 0.5f;
                const float by = rt.bounds.min_pt.y;
                const float cz = (rt.bounds.min_pt.z + rt.bounds.max_pt.z) * 0.5f;
                const float c = std::cos(yaw), s = std::sin(yaw);

                const uint32_t vbase = static_cast<uint32_t>(pos->size());
                pos->reserve(pos->size() + mp.size());
                nrm->reserve(nrm->size() + mp.size());
                uvs->reserve(uvs->size() + mp.size());
                for (std::size_t vi = 0; vi < mp.size(); ++vi) {
                    const float lx = (mp[vi].x - cx) * sx;
                    const float ly = (mp[vi].y - by) * sy;
                    const float lz = (mp[vi].z - cz) * sz;
                    // Same convention as BuildingSpec::local_to_world: local +X -> (cos, +sin), local +Z -> (-sin, cos)
                    pos->push_back({
                        world_base.x + lx * c - lz * s,
                        world_base.y + ly,
                        world_base.z + lx * s + lz * c,
                    });
                    if (has_n) {
                        // Normals follow the inverse (non-uniform) scale, then the same rotation.
                        const Vec3f& mn = (*m.normals)[vi];
                        const Vec3f ln{mn.x / sx, mn.y / sy, mn.z / sz};
                        Vec3f wn{ln.x * c - ln.z * s, ln.y, ln.x * s + ln.z * c};
                        const float nl = std::max(1e-5f, std::sqrt(wn.x * wn.x + wn.y * wn.y + wn.z * wn.z));
                        nrm->push_back({wn.x / nl, wn.y / nl, wn.z / nl});
                    } else {
                        nrm->push_back({0.0f, 1.0f, 0.0f});
                    }
                    uvs->push_back(has_uv ? (*m.uvs)[vi] : Vec2f{0.0f, 0.0f});
                }
                idx->reserve(idx->size() + mi.size());
                for (uint32_t ii : mi) idx->push_back(vbase + ii);

                // Also emit HISM-ready instance record (for Unreal Engine 5 PCG/InstancedStaticMesh!)
                inst_set->positions.push_back(world_base);
                inst_set->normals.push_back({0.0f, 1.0f, 0.0f});
                inst_set->yaw_radians.push_back(yaw);
                inst_set->scales.push_back((sx + sy + sz) / 3.0f);
                inst_set->prototype_ids.push_back(rt.proto_id);
                inst_set->health.push_back(1.0f);
            };

            const auto& buildings = inputs[0].city->buildings;
            const std::size_t count = (max_b == 0) ? buildings.size() : std::min(max_b, buildings.size());
            std::size_t modules_assembled = 0;

            for (std::size_t bi = 0; bi < count; ++bi) {
                const auto& b = buildings[bi];
                if (b.shape == BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 3) {
                    // Snap external HD facade modules along EVERY polygonal wall-to-wall edge!
                    const std::size_t n = b.footprint_polygon.size();
                    for (std::size_t ei = 0; ei < n; ++ei) {
                        const Vec3f& p0 = b.footprint_polygon[ei];
                        const Vec3f& p1 = b.footprint_polygon[(ei + 1) % n];
                        const float dx = p1.x - p0.x, dz = p1.z - p0.z;
                        const float elen = std::sqrt(dx * dx + dz * dz);
                        if (elen < 1.5f) continue;
                        const int bays = std::max(1, static_cast<int>(std::round(elen / std::max(2.5f, kit.base_grid_unit))));
                        const float bay_w = elen / static_cast<float>(bays);
                        // Outward normal of a CCW footprint edge; the module's local +Z must face it.
                        const float out_x = dz / elen, out_z = -dx / elen;
                        const float yaw = std::atan2(-out_x, out_z);
                        const int door_bay = (ei == 0) ? facade_door_bay(p0, p1, b.entrance_world_pos, bays) : -1;
                        for (uint32_t f = 0; f < b.floors; ++f) {
                            const float fy = b.center.y + static_cast<float>(f) * b.floor_height_m;
                            for (int bi2 = 0; bi2 < bays; ++bi2) {
                                const float t = (static_cast<float>(bi2) + 0.5f) / static_cast<float>(bays);
                                const Vec3f bp{p0.x + dx * t, fy, p0.z + dz * t};
                                const char* role = (f == 0 && bi2 == door_bay) ? "wall_door" : "wall_window";
                                if (const auto* rt = match_piece(role)) {
                                    append_piece_transformed(*rt, bp, yaw, bay_w, b.floor_height_m, 0.45f);
                                    ++modules_assembled;
                                }
                            }
                        }
                    }
                    // Top polygonal roof crown cap
                    if (const auto* rrt = match_piece("roof")) {
                        // The cap covers the real footprint: polygon bounds measured in the building's local frame.
                        float rx0 = 0.0f, rx1 = 0.0f, rz0 = 0.0f, rz1 = 0.0f;
                        building_local_bounds(b, rx0, rx1, rz0, rz1);
                        const float ry = static_cast<float>(b.floors) * b.floor_height_m;
                        const Vec3f roof_base = b.local_to_world({(rx0 + rx1) * 0.5f, ry, (rz0 + rz1) * 0.5f});
                        append_piece_transformed(*rrt, roof_base, b.yaw_rad,
                                                 std::max(0.3f, rx1 - rx0), 2.2f, std::max(0.3f, rz1 - rz0));
                        ++modules_assembled;
                    }
                } else {
                    for (const auto& pl : b.placements) {
                        if (pl.is_interior && !include_int) continue;
                        if (const auto* rt = match_piece(pl.piece_id)) {
                            append_piece_transformed(*rt, pl.world_pos, pl.yaw_rad,
                                                     std::max(0.3f, pl.scale.x),
                                                     std::max(0.3f, pl.scale.y),
                                                     std::max(0.3f, pl.scale.z));
                            ++modules_assembled;
                        }
                    }
                }
            }

            auto mesh = std::make_shared<PolyMesh>();
            mesh->positions = pos;
            mesh->normals = nrm;
            mesh->uvs = uvs;
            mesh->indices = idx;
            mesh->material_name = "SeedxelModularKit_" + kit.name;
            mesh->residency = BufferResidency::CpuOnly;

            res.output = inputs[0];
            res.output.modular_kit = std::make_shared<ModularKit>(std::move(kit));
            res.output.mesh = std::move(mesh);
            res.output.instances = std::move(inst_set);
            res.output.metadata["modular_kit_modules_assembled"] = std::to_string(modules_assembled);
            res.output.metadata["modular_kit_prototypes"] = std::to_string(runtimes.size());
            res.output.metadata["modular_kit_instances"] = std::to_string(res.output.instances->count() - upstream_instances);
            res.output.metadata["modular_kit_upstream_instances"] = std::to_string(upstream_instances);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 4. city.apply_cga_grammar (Scriptable JSON CGA Split-Grammar for per-zone Facade Rules!)
    registry.register_op({
        "city.apply_cga_grammar",
        "City",
        "Applies a scriptable JSON CGA facade split-grammar (ground arcades, wrought-iron balconies, 3D mansard dormers, cylindrical corner turrets, floor scaling) per urban zone.",
        1,
        1,
        {
            {"cga_rules_json", "CGA Rules JSON", "JSON object mapping zone names ('Historic','Commercial','Downtown','Residential') to facade split rules",
             std::string("{\"Historic\":{\"ground\":\"arcade\",\"mid\":\"balcony\",\"attic\":\"mansard_dormers\",\"corner\":\"turret\"},\"Commercial\":{\"ground\":\"arcade\",\"attic\":\"mansard_dormers\"}}")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "city.apply_cga_grammar requires a CityLayout on input 0";
                return res;
            }
            const std::string raw = param_str(node, "cga_rules_json", "{}");
            nlohmann::json rules;
            try {
                rules = nlohmann::json::parse(raw);
            } catch (const std::exception& e) {
                res.error = std::string("Invalid cga_rules_json: ") + e.what();
                return res;
            }

            auto city = std::make_shared<CityLayout>(*inputs[0].city);
            auto zone_key = [](BuildingZone z) -> const char* {
                switch (z) {
                    case BuildingZone::Downtown: return "Downtown";
                    case BuildingZone::Commercial: return "Commercial";
                    case BuildingZone::Residential: return "Residential";
                    case BuildingZone::Industrial: return "Industrial";
                    case BuildingZone::Historic: return "Historic";
                    default: return "Park";
                }
            };

            uint32_t styled = 0;
            for (auto& b : city->buildings) {
                if (b.civic_kind != CivicLandmarkKind::None) continue;
                const char* zk = zone_key(b.zone);
                if (!rules.is_object() || !rules.contains(zk) || !rules[zk].is_object()) continue;
                const auto& r = rules[zk];
                // Non-string rule values are ignored instead of throwing a JSON type error.
                auto rule_is = [&r](const char* key, const char* value) -> bool {
                    const auto it = r.find(key);
                    return it != r.end() && it->is_string() && it->get<std::string>() == value;
                };
                auto has_rule = [&r](const char* key) -> bool {
                    const auto it = r.find(key);
                    return it != r.end() && it->is_string();
                };
                if (has_rule("ground")) b.has_ground_arcades = rule_is("ground", "arcade");
                if (has_rule("mid")) b.has_balconies = rule_is("mid", "balcony");
                if (has_rule("attic")) b.has_dormers = rule_is("attic", "mansard_dormers");
                if (has_rule("corner") && b.is_corner) b.has_corner_turret = rule_is("corner", "turret");
                ++styled;
            }

            res.output = inputs[0];
            res.output.city = std::move(city);
            res.output.metadata["cga_styled_buildings"] = std::to_string(styled);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    register_nav_operators(registry);
    register_micro_detail_operators(registry);
}

} // namespace sx::ops
