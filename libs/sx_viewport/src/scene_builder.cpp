#include "viewport_internal.hpp"
#include "sx/core/city.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/parallel.hpp"
#include "sx/core/world.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace sx::viewport::detail {

namespace {

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

Vec3f terrain_color(float norm_h, float max_h, float ny, float water_mask, float snow_mask, float flow_val,
                    float urban_mask, bool is_winter, float crop_mask = 0.0f, float bedrock_mask = 0.0f,
                    float wx = 0.0f, float wz = 0.0f) {
    auto lerp3 = [](const Vec3f& a, const Vec3f& b, float t) -> Vec3f {
        return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
    };
    const Vec3f valley_grass{0.17f, 0.32f, 0.12f};
    const Vec3f alpine_meadow{0.29f, 0.35f, 0.16f};
    const Vec3f riverbed_gravel{0.34f, 0.31f, 0.26f};
    const Vec3f dark_granite{0.17f, 0.18f, 0.22f};
    const Vec3f strat_limestone{0.34f, 0.32f, 0.29f};
    const Vec3f winter_slate{0.21f, 0.23f, 0.27f};
    const Vec3f snow{0.94f, 0.96f, 0.99f};

    Vec3f c = is_winter
        ? lerp3(winter_slate, dark_granite, std::clamp(norm_h, 0.0f, 1.0f))
        : (norm_h < 0.50f ? lerp3(valley_grass, alpine_meadow, norm_h / 0.50f)
                          : lerp3(alpine_meadow, dark_granite, (norm_h - 0.50f) / 0.50f));

    // Peri-urban Voronoi agricultural patchwork (golden wheat, ploughed loam, meadow pasture, terraced vineyards!)
    if (crop_mask > 0.05f && urban_mask < 0.15f && water_mask < 0.05f && !is_winter) {
        const float stripe = 0.92f + 0.08f * std::sin((wx + wz * 0.6f) * 1.4f);
        Vec3f crop_col{0.64f, 0.53f, 0.20f}; // Golden wheat
        if (crop_mask > 0.88f) crop_col = {0.26f, 0.39f, 0.14f};      // Terraced slope vineyard
        else if (crop_mask > 0.62f) crop_col = {0.24f, 0.43f, 0.15f}; // Lush rural pasture
        else if (crop_mask > 0.38f) crop_col = {0.35f, 0.24f, 0.15f}; // Rich ploughed earth
        c = lerp3(c, crop_col * stripe, 0.84f);
    }

    // Wet sand/pebble riverbank where water touches terrain
    if (water_mask > 0.02f) {
        c = lerp3(c, riverbed_gravel, std::clamp(water_mask * 1.4f, 0.0f, 0.9f));
    }
    // Hydraulic gully darkening
    if (flow_val > 0.12f && !is_winter) {
        c = lerp3(c, {0.18f, 0.20f, 0.15f}, std::clamp((flow_val - 0.12f) * 0.8f, 0.0f, 0.5f));
    }

    // Cohesive paved stone urban blocks inside downtown & commercial city districts!
    if (urban_mask > 0.08f && water_mask < 0.04f && !is_winter) {
        const float u_blend = std::clamp((urban_mask - 0.08f) / 0.52f, 0.0f, 0.95f);
        c = lerp3(c, {0.55f, 0.53f, 0.50f}, u_blend);
    }

    // Two-layer exposed stratified bedrock ledges + sharp alpine rock cliffs (snow NEVER covers steep rock faces!)
    const float cliff = std::clamp((0.86f - ny) * 5.2f, 0.0f, 1.0f);
    const float rock_w = std::max(cliff, std::clamp((bedrock_mask - 0.52f) * 1.8f, 0.0f, 0.82f) * (1.0f - std::clamp(urban_mask * 2.0f, 0.0f, 1.0f)));
    const float strata_band = 0.5f + 0.5f * std::sin(norm_h * 46.0f);
    c = lerp3(c, lerp3(dark_granite, strat_limestone, strata_band * 0.55f), rock_w);

    // Realistic alpine snowline (only on flatter ledges & high ridges!)
    float snow_w = snow_mask;
    if (max_h > 105.0f && norm_h > 0.78f) {
        snow_w = std::max(snow_w, ((norm_h - 0.78f) / 0.22f) * std::clamp((ny - 0.76f) * 5.0f, 0.0f, 1.0f));
    }
    snow_w *= (1.0f - std::clamp(cliff * 1.35f, 0.0f, 1.0f));
    if (snow_w > 0.04f) {
        c = lerp3(c, snow, std::clamp(snow_w, 0.0f, 0.96f));
    }
    return c;
}

} // namespace

// Sculpted organic multi-cluster foliage sphere (icosahedron-like faceted dome for lush deciduous trees & rooftop gardens!)
void append_foliage_cluster(std::vector<Vertex3D>& verts,
                            std::vector<uint32_t>& inds,
                            const Vec3f& center,
                            float rx, float ry, float rz,
                            const Vec3f& col,
                            float mat_id) {
    constexpr int kRings = 4;
    constexpr int kSegs = 8;
    const uint32_t base = static_cast<uint32_t>(verts.size());
    for (int r = 0; r <= kRings; ++r) {
        const float phi = 3.14159265f * static_cast<float>(r) / static_cast<float>(kRings);
        const float sp = std::sin(phi), cp = std::cos(phi);
        for (int s = 0; s <= kSegs; ++s) {
            const float th = 6.2831853f * static_cast<float>(s) / static_cast<float>(kSegs);
            const float jitter = 0.88f + 0.24f * std::sin(th * 3.0f + phi * 2.0f);
            const Vec3f n{sp * std::cos(th), cp, sp * std::sin(th)};
            const Vec3f p{center.x + n.x * rx * jitter, center.y + n.y * ry * jitter, center.z + n.z * rz * jitter};
            const float shade = 0.78f + 0.28f * std::clamp(n.y * 0.5f + 0.5f, 0.0f, 1.0f);
            verts.push_back({p.x, p.y, p.z, n.x, n.y, n.z, col.x * shade, col.y * shade, col.z * shade,
                             static_cast<float>(s), static_cast<float>(r), mat_id});
        }
    }
    for (int r = 0; r < kRings; ++r) {
        for (int s = 0; s < kSegs; ++s) {
            const uint32_t a = base + static_cast<uint32_t>(r * (kSegs + 1) + s);
            const uint32_t b = a + static_cast<uint32_t>(kSegs + 1);
            inds.push_back(a); inds.push_back(b); inds.push_back(a + 1);
            inds.push_back(a + 1); inds.push_back(b); inds.push_back(b + 1);
        }
    }
}

// Emits a box with real-world meter facade UVs (u = horizontal meters, v = elevation from base_y in meters)
void append_arch_box(std::vector<Vertex3D>& verts,
                     std::vector<uint32_t>& inds,
                     const Vec3f& center,
                     float yaw_rad,
                     float sx,
                     float sy,
                     float sz,
                     const Vec3f& col,
                     float wall_mat_id,
                     float roof_mat_id,
                     float v_base_offset) {
    const float hx = sx * 0.5f, hy = sy * 0.5f, hz = sz * 0.5f;
    const float c = std::cos(yaw_rad), s = std::sin(yaw_rad);
    auto xp = [&](float x, float y, float z) -> Vec3f {
        return {center.x + x * c - z * s, center.y + y, center.z + x * s + z * c};
    };
    auto xd = [&](float x, float y, float z) -> Vec3f {
        return {x * c - z * s, y, x * s + z * c};
    };
    struct Face { Vec3f n; Vec3f v[4]; float umax; float vmax; float mat; };
    const Face faces[6] = {
        {{0, 0, 1},  {{-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz}}, sx, sy, wall_mat_id},
        {{0, 0, -1}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, hy, -hz}, {hx, hy, -hz}}, sx, sy, wall_mat_id},
        {{1, 0, 0},  {{hx, -hy, hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}}, sz, sy, wall_mat_id},
        {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, -hy, hz}, {-hx, hy, hz}, {-hx, hy, -hz}}, sz, sy, wall_mat_id},
        {{0, 1, 0},  {{-hx, hy, hz}, {hx, hy, hz}, {hx, hy, -hz}, {-hx, hy, -hz}}, sx, sz, roof_mat_id},
        {{0, -1, 0}, {{-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {-hx, -hy, hz}}, sx, sz, roof_mat_id},
    };
    for (int fi = 0; fi < 6; ++fi) {
        const auto& f = faces[fi];
        const uint32_t base = static_cast<uint32_t>(verts.size());
        const Vec3f wn = xd(f.n.x, f.n.y, f.n.z);
        const float v0 = (fi < 4) ? v_base_offset : 0.0f;
        const float v1 = v0 + f.vmax;
        const Vec2f fuv[4] = {{0.0f, v0}, {f.umax, v0}, {f.umax, v1}, {0.0f, v1}};
        for (int k = 0; k < 4; ++k) {
            const Vec3f wp = xp(f.v[k].x, f.v[k].y, f.v[k].z);
            verts.push_back({wp.x, wp.y, wp.z, wn.x, wn.y, wn.z, col.x, col.y, col.z, fuv[k].x, fuv[k].y, f.mat});
        }
        inds.push_back(base + 0); inds.push_back(base + 1); inds.push_back(base + 2);
        inds.push_back(base + 0); inds.push_back(base + 2); inds.push_back(base + 3);
    }
}

namespace {

// Lush Sculpted Deciduous Boulevard / Park Tree (Stone planter + dark trunk + 5 organic canopy lobes!)
void append_boulevard_tree(std::vector<Vertex3D>& verts,
                           std::vector<uint32_t>& inds,
                           const Vec3f& base_pos,
                           uint32_t seed_id,
                           bool with_planter = true) {
    const float sc = 0.85f + hash_unit_f32(7171u, seed_id, 1u) * 0.42f;
    if (with_planter) {
        append_arch_box(verts, inds, {base_pos.x, base_pos.y + 0.25f, base_pos.z}, 0.0f,
                        1.7f, 0.55f, 1.7f, {0.48f, 0.47f, 0.45f}, 2.0f, 2.0f);
    }
    // Tapered dark bark trunk
    append_arch_box(verts, inds, {base_pos.x, base_pos.y + 1.8f * sc, base_pos.z}, 0.3f,
                    0.38f * sc, 3.6f * sc, 0.38f * sc, {0.26f, 0.18f, 0.12f}, 7.0f, 7.0f);
    // Rich palette: vibrant park emerald, warm olive-green, or sunlit golden-autumn maple
    const float v = hash_unit_f32(7171u, seed_id, 2u);
    const Vec3f canopy_col = (v > 0.80f) ? Vec3f{0.66f, 0.36f, 0.10f}
                           : ((v > 0.62f) ? Vec3f{0.48f, 0.44f, 0.12f}
                                          : Vec3f{0.13f + 0.06f * v, 0.36f + 0.08f * v, 0.11f});
    const float cy = base_pos.y + 4.3f * sc;
    append_foliage_cluster(verts, inds, {base_pos.x, cy + 0.7f * sc, base_pos.z}, 1.85f * sc, 1.55f * sc, 1.85f * sc, canopy_col);
    append_foliage_cluster(verts, inds, {base_pos.x + 1.15f * sc, cy - 0.1f * sc, base_pos.z + 0.5f * sc}, 1.35f * sc, 1.15f * sc, 1.35f * sc, canopy_col * 0.94f);
    append_foliage_cluster(verts, inds, {base_pos.x - 1.10f * sc, cy - 0.15f * sc, base_pos.z + 0.7f * sc}, 1.30f * sc, 1.10f * sc, 1.30f * sc, canopy_col * 0.90f);
    append_foliage_cluster(verts, inds, {base_pos.x + 0.25f * sc, cy - 0.05f * sc, base_pos.z - 1.15f * sc}, 1.35f * sc, 1.15f * sc, 1.35f * sc, canopy_col * 0.96f);
}

// Realistic 3D City Vehicles (Sedans, Yellow Taxis, Delivery Vans & Modern Transit Buses!)
void append_3d_vehicle(std::vector<Vertex3D>& verts,
                       std::vector<uint32_t>& inds,
                       const Vec3f& ground_pos,
                       float yaw_rad,
                       uint32_t veh_seed) {
    const float c = std::cos(yaw_rad), s = std::sin(yaw_rad);
    auto to_world = [&](float lx, float ly, float lz) -> Vec3f {
        return {ground_pos.x + lx * c - lz * s, ground_pos.y + ly, ground_pos.z + lx * s + lz * c};
    };

    const uint32_t kind = veh_seed % 10u;
    const bool is_bus = (kind == 0u);
    const bool is_van = (kind == 1u || kind == 2u);
    const bool is_taxi = (kind == 3u || kind == 4u);

    const Vec3f car_pal[6] = {
        {0.76f, 0.78f, 0.82f}, // Metallic silver
        {0.14f, 0.22f, 0.38f}, // Deep midnight navy
        {0.68f, 0.14f, 0.14f}, // Crimson red
        {0.88f, 0.88f, 0.86f}, // Pearl white
        {0.20f, 0.22f, 0.24f}, // Graphite charcoal
        {0.18f, 0.38f, 0.34f}, // Forest teal
    };

    if (is_bus) {
        // Modern 9.6m Urban Transit Bus (Blue/White livery + panoramic dark windows + head/tail lights!)
        const Vec3f bus_col = (veh_seed % 2u == 0u) ? Vec3f{0.14f, 0.42f, 0.74f} : Vec3f{0.74f, 0.18f, 0.16f};
        append_arch_box(verts, inds, to_world(0, 1.05f, 0), yaw_rad, 2.45f, 1.25f, 9.6f, bus_col, 11.0f, 11.0f);
        append_arch_box(verts, inds, to_world(0, 2.25f, 0), yaw_rad, 2.42f, 1.18f, 9.4f, {0.10f, 0.14f, 0.20f}, 4.0f, 11.0f);
        append_arch_box(verts, inds, to_world(0, 2.95f, 0), yaw_rad, 2.38f, 0.24f, 9.3f, {0.86f, 0.88f, 0.90f}, 11.0f, 11.0f);
        // 4 wheels
        for (float wz : {-3.1f, 3.1f}) {
            for (float wx : {-1.15f, 1.15f}) {
                append_arch_box(verts, inds, to_world(wx, 0.45f, wz), yaw_rad, 0.32f, 0.88f, 0.88f, {0.08f, 0.08f, 0.09f}, 5.0f, 5.0f);
            }
        }
        // Glowing headlights (+Z) & red taillights (-Z)
        for (float wx : {-0.85f, 0.85f}) {
            append_arch_box(verts, inds, to_world(wx, 0.85f, 4.82f), yaw_rad, 0.36f, 0.22f, 0.10f, {1.0f, 0.95f, 0.75f}, 9.0f, 9.0f);
            append_arch_box(verts, inds, to_world(wx, 0.90f, -4.82f), yaw_rad, 0.38f, 0.24f, 0.10f, {0.95f, 0.08f, 0.06f}, 12.0f, 12.0f);
        }
    } else if (is_van) {
        // White Urban Delivery Van
        append_arch_box(verts, inds, to_world(0, 0.95f, 0), yaw_rad, 2.05f, 1.10f, 5.1f, {0.88f, 0.89f, 0.91f}, 11.0f, 11.0f);
        append_arch_box(verts, inds, to_world(0, 1.85f, -0.35f), yaw_rad, 2.00f, 0.92f, 4.1f, {0.86f, 0.87f, 0.89f}, 11.0f, 11.0f);
        append_arch_box(verts, inds, to_world(0, 1.75f, 1.80f), yaw_rad, 1.86f, 0.72f, 0.45f, {0.10f, 0.14f, 0.20f}, 4.0f, 4.0f);
        for (float wz : {-1.55f, 1.55f}) {
            for (float wx : {-0.95f, 0.95f}) {
                append_arch_box(verts, inds, to_world(wx, 0.38f, wz), yaw_rad, 0.28f, 0.72f, 0.72f, {0.08f, 0.08f, 0.09f}, 5.0f, 5.0f);
            }
        }
        for (float wx : {-0.68f, 0.68f}) {
            append_arch_box(verts, inds, to_world(wx, 0.78f, 2.57f), yaw_rad, 0.32f, 0.18f, 0.10f, {1.0f, 0.95f, 0.75f}, 9.0f, 9.0f);
            append_arch_box(verts, inds, to_world(wx, 0.82f, -2.57f), yaw_rad, 0.32f, 0.18f, 0.10f, {0.95f, 0.08f, 0.06f}, 12.0f, 12.0f);
        }
    } else {
        // Sleek Sedan / Yellow City Taxi
        const Vec3f body_col = is_taxi ? Vec3f{0.94f, 0.72f, 0.08f} : car_pal[veh_seed % 6u];
        append_arch_box(verts, inds, to_world(0, 0.68f, 0), yaw_rad, 1.88f, 0.72f, 4.45f, body_col, 11.0f, 11.0f);
        append_arch_box(verts, inds, to_world(0, 1.28f, -0.20f), yaw_rad, 1.66f, 0.58f, 2.35f, {0.10f, 0.14f, 0.20f}, 4.0f, 11.0f);
        append_arch_box(verts, inds, to_world(0, 1.58f, -0.20f), yaw_rad, 1.58f, 0.08f, 2.15f, body_col, 11.0f, 11.0f);
        if (is_taxi) {
            append_arch_box(verts, inds, to_world(0, 1.74f, -0.15f), yaw_rad, 0.62f, 0.22f, 0.28f, {1.0f, 0.86f, 0.30f}, 9.0f, 9.0f);
        }
        for (float wz : {-1.32f, 1.32f}) {
            for (float wx : {-0.88f, 0.88f}) {
                append_arch_box(verts, inds, to_world(wx, 0.34f, wz), yaw_rad, 0.26f, 0.66f, 0.66f, {0.08f, 0.08f, 0.09f}, 5.0f, 5.0f);
            }
        }
        for (float wx : {-0.64f, 0.64f}) {
            append_arch_box(verts, inds, to_world(wx, 0.68f, 2.24f), yaw_rad, 0.30f, 0.16f, 0.08f, {1.0f, 0.95f, 0.75f}, 9.0f, 9.0f);
            append_arch_box(verts, inds, to_world(wx, 0.72f, -2.24f), yaw_rad, 0.30f, 0.16f, 0.08f, {0.95f, 0.08f, 0.06f}, 12.0f, 12.0f);
        }
    }
}

// Clean vertical N-sided cylindrical prism helper (used by Haussmann corner turrets & harbor lighthouses)
void append_cyl_prism(std::vector<Vertex3D>& verts,
                      std::vector<uint32_t>& inds,
                      const Vec3f& base_center,
                      float radius,
                      float height,
                      int sides,
                      const Vec3f& col,
                      float wall_mat,
                      float top_mat) {
    const uint32_t vb = static_cast<uint32_t>(verts.size());
    const float y0 = base_center.y;
    const float y1 = base_center.y + height;
    for (int i = 0; i <= sides; ++i) {
        const float a = static_cast<float>(i) * 6.2831853f / static_cast<float>(sides);
        const float nx = std::cos(a), nz = std::sin(a);
        const float u = static_cast<float>(i) * (6.2831853f * radius / static_cast<float>(sides));
        verts.push_back({base_center.x + nx * radius, y0, base_center.z + nz * radius, nx, 0.0f, nz, col.x, col.y, col.z, u, 0.0f, wall_mat});
        verts.push_back({base_center.x + nx * radius, y1, base_center.z + nz * radius, nx, 0.0f, nz, col.x, col.y, col.z, u, height, wall_mat});
    }
    for (int i = 0; i < sides; ++i) {
        const uint32_t r0 = vb + static_cast<uint32_t>(i * 2);
        inds.push_back(r0); inds.push_back(r0 + 2); inds.push_back(r0 + 1);
        inds.push_back(r0 + 1); inds.push_back(r0 + 2); inds.push_back(r0 + 3);
    }
    // Top cap
    const uint32_t c_idx = static_cast<uint32_t>(verts.size());
    verts.push_back({base_center.x, y1, base_center.z, 0.0f, 1.0f, 0.0f, col.x, col.y, col.z, 0.5f, 0.5f, top_mat});
    for (int i = 0; i <= sides; ++i) {
        const float a = static_cast<float>(i) * 6.2831853f / static_cast<float>(sides);
        verts.push_back({base_center.x + std::cos(a) * radius, y1, base_center.z + std::sin(a) * radius,
                         0.0f, 1.0f, 0.0f, col.x, col.y, col.z, 0.5f, 0.5f, top_mat});
    }
    for (int i = 0; i < sides; ++i) {
        inds.push_back(c_idx);
        inds.push_back(c_idx + 1u + static_cast<uint32_t>(i + 1));
        inds.push_back(c_idx + 1u + static_cast<uint32_t>(i));
    }
}

// Emits a crisp 3D diagonal strut / suspension cable between points A and B
void append_cable_strut(std::vector<Vertex3D>& verts,
                        std::vector<uint32_t>& inds,
                        const Vec3f& a,
                        const Vec3f& b,
                        float half_w,
                        const Vec3f& col,
                        float mat_id = 5.0f) {
    const Vec3f d = b - a;
    const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    if (len < 1e-3f) return;
    const Vec3f fwd = d * (1.0f / len);
    const Vec3f up = (std::abs(fwd.y) < 0.92f) ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0};
    const Vec3f right = normalize(cross3(fwd, up)) * half_w;
    const Vec3f perp = normalize(cross3(right, fwd)) * half_w;

    auto emit_quad = [&](const Vec3f& o0, const Vec3f& o1) {
        const Vec3f n = normalize(cross3(b - a, o1 - o0));
        const uint32_t base = static_cast<uint32_t>(verts.size());
        const Vec3f p0 = a + o0, p1 = a + o1, p2 = b + o1, p3 = b + o0;
        verts.push_back({p0.x, p0.y, p0.z, n.x, n.y, n.z, col.x, col.y, col.z, 0, 0, mat_id});
        verts.push_back({p1.x, p1.y, p1.z, n.x, n.y, n.z, col.x, col.y, col.z, 1, 0, mat_id});
        verts.push_back({p2.x, p2.y, p2.z, n.x, n.y, n.z, col.x, col.y, col.z, 1, len, mat_id});
        verts.push_back({p3.x, p3.y, p3.z, n.x, n.y, n.z, col.x, col.y, col.z, 0, len, mat_id});
        inds.push_back(base); inds.push_back(base + 1); inds.push_back(base + 2);
        inds.push_back(base); inds.push_back(base + 2); inds.push_back(base + 3);
    };
    emit_quad(right * -1.0f, right);
    emit_quad(perp * -1.0f, perp);
}

// Crisp 3D Road Asphalt Ribbons + Raised Concrete Sidewalks floating cleanly over graded terrain!
void append_3d_road_network(std::vector<Vertex3D>& verts,
                            std::vector<uint32_t>& inds,
                            const CurveNetwork& net,
                            const Heightfield* hf,
                            const std::vector<float>* hcol,
                            Bounds3f& out_bounds) {
    auto sample_ground = [&](float wx, float wz, float fallback_y) -> float {
        if (!hf || !hcol) return fallback_y;
        const float u = std::clamp(wx / std::max(1e-3f, hf->world_size_x), 0.0f, 1.0f) * static_cast<float>(hf->width - 1u);
        const float v = std::clamp(wz / std::max(1e-3f, hf->world_size_z), 0.0f, 1.0f) * static_cast<float>(hf->height - 1u);
        const uint32_t x0 = static_cast<uint32_t>(u);
        const uint32_t y0 = static_cast<uint32_t>(v);
        const uint32_t x1 = std::min(hf->width - 1u, x0 + 1u);
        const uint32_t y1 = std::min(hf->height - 1u, y0 + 1u);
        const float fx = u - static_cast<float>(x0);
        const float fy = v - static_cast<float>(y0);
        const float h00 = (*hcol)[static_cast<std::size_t>(y0) * hf->width + x0];
        const float h10 = (*hcol)[static_cast<std::size_t>(y0) * hf->width + x1];
        const float h01 = (*hcol)[static_cast<std::size_t>(y1) * hf->width + x0];
        const float h11 = (*hcol)[static_cast<std::size_t>(y1) * hf->width + x1];
        return (h00 * (1 - fx) + h10 * fx) * (1 - fy) + (h01 * (1 - fx) + h11 * fx) * fy;
    };

    auto sample_layer = [&](const FloatColumnPtr& col, float wx, float wz) -> float {
        if (!hf || !col) return 0.0f;
        const uint32_t gx = static_cast<uint32_t>(std::clamp(wx / std::max(1e-3f, hf->world_size_x), 0.0f, 1.0f) * static_cast<float>(hf->width - 1u));
        const uint32_t gy = static_cast<uint32_t>(std::clamp(wz / std::max(1e-3f, hf->world_size_z), 0.0f, 1.0f) * static_cast<float>(hf->height - 1u));
        return (*col)[static_cast<std::size_t>(gy) * hf->width + gx];
    };
    const FloatColumnPtr water_mask = hf ? hf->layer("water_mask") : nullptr;
    const FloatColumnPtr water_depth = hf ? hf->layer("water_depth") : nullptr;

    auto sample_deck_y = [&](float wx, float wz, float fallback_y, bool* out_on_bridge = nullptr) -> float {
        const float gy = sample_ground(wx, wz, fallback_y);
        if (water_mask) {
            const float wm = sample_layer(water_mask, wx, wz);
            if (wm > 0.08f) {
                const float wd = water_depth ? sample_layer(water_depth, wx, wz) : (wm * 2.5f);
                if (out_on_bridge) *out_on_bridge = true;
                return gy + std::max(0.5f, wd) + 3.6f; // Elevated engineered bridge deck over rivers & lakes!
            }
        }
        if (out_on_bridge) *out_on_bridge = false;
        return gy;
    };

    auto emit_ribbon = [&](const std::vector<Vec3f>& raw_pts, float off_l, float off_r, float y_lift,
                           float mat_id, const Vec3f& col, bool emit_skirts, bool emit_bridge_structures = false) {
        if (raw_pts.size() < 2) return;
        // Densify polyline every 3.5m so roads hug hills tightly with ZERO terrain poke-through!
        std::vector<Vec3f> pts;
        pts.reserve(raw_pts.size() * 3);
        pts.push_back(raw_pts.front());
        for (std::size_t i = 0; i + 1 < raw_pts.size(); ++i) {
            const Vec3f& a = raw_pts[i];
            const Vec3f& b = raw_pts[i + 1];
            const float seg = std::sqrt((b.x - a.x) * (b.x - a.x) + (b.z - a.z) * (b.z - a.z));
            const int subs = std::max(1, static_cast<int>(std::ceil(seg / 3.5f)));
            for (int k = 1; k <= subs; ++k) {
                const float t = static_cast<float>(k) / static_cast<float>(subs);
                pts.push_back({a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t});
            }
        }

        const uint32_t base = static_cast<uint32_t>(verts.size());
        float arc = 0.0f;
        std::vector<Vec3f> left_edge, right_edge;
        left_edge.reserve(pts.size());
        right_edge.reserve(pts.size());

        for (std::size_t s = 0; s < pts.size(); ++s) {
            if (s > 0) {
                const Vec3f d = pts[s] - pts[s - 1];
                arc += std::sqrt(d.x * d.x + d.z * d.z);
            }
            const Vec3f& cur = pts[s];
            Vec3f tan = (s + 1 < pts.size()) ? (pts[s + 1] - cur) : (cur - pts[s - 1]);
            const float l2 = std::max(1e-4f, std::sqrt(tan.x * tan.x + tan.z * tan.z));
            const float rx = -tan.z / l2;
            const float rz = tan.x / l2;

            const float lx = cur.x + rx * off_l, lz = cur.z + rz * off_l;
            const float rxp = cur.x + rx * off_r, rzp = cur.z + rz * off_r;
            const float mx = (lx + rxp) * 0.5f, mz = (lz + rzp) * 0.5f;
            bool b_l = false, b_c = false, b_r = false;
            const float hl = sample_deck_y(lx, lz, cur.y, &b_l);
            const float hc = sample_deck_y(mx, mz, cur.y, &b_c);
            const float hr = sample_deck_y(rxp, rzp, cur.y, &b_r);
            const float yc = std::max({hl, hc, hr}) + y_lift;

            left_edge.push_back({lx, yc, lz});
            right_edge.push_back({rxp, yc, rzp});
            verts.push_back({lx, yc, lz, 0.0f, 1.0f, 0.0f, col.x, col.y, col.z, 0.0f, arc, mat_id});
            verts.push_back({rxp, yc, rzp, 0.0f, 1.0f, 0.0f, col.x, col.y, col.z, 1.0f, arc, mat_id});
            out_bounds.expand({lx, yc, lz});

            // Auto-engineered 3D Bridge Piers, Guardrails & Cable-Stayed Pylons over Rivers & Lakes!
            if (emit_bridge_structures && (b_l || b_c || b_r)) {
                const float byaw = std::atan2(-tan.x / l2, tan.z / l2);
                // Side steel safety railing posts
                append_arch_box(verts, inds, {lx, yc + 0.65f, lz}, byaw, 0.25f, 1.15f, 3.6f, {0.62f, 0.65f, 0.70f}, 5.0f, 5.0f);
                append_arch_box(verts, inds, {rxp, yc + 0.65f, rzp}, byaw, 0.25f, 1.15f, 3.6f, {0.62f, 0.65f, 0.70f}, 5.0f, 5.0f);
                // Every 4th sample (~14m): Concrete bridge pier into riverbed + tall steel pylon with glowing top!
                if (s % 4u == 2u) {
                    const float bed_y = sample_ground(mx, mz, cur.y);
                    const float pier_h = std::max(4.0f, yc - bed_y + 2.0f);
                    append_arch_box(verts, inds, {mx, yc - pier_h * 0.5f, mz}, byaw, (off_r - off_l) * 0.85f, pier_h, 1.6f, {0.50f, 0.51f, 0.52f}, 2.0f, 2.0f);
                    append_arch_box(verts, inds, {lx, yc + 7.2f, lz}, byaw, 0.75f, 14.4f, 0.75f, {0.78f, 0.80f, 0.84f}, 5.0f, 5.0f);
                    append_arch_box(verts, inds, {rxp, yc + 7.2f, rzp}, byaw, 0.75f, 14.4f, 0.75f, {0.78f, 0.80f, 0.84f}, 5.0f, 5.0f);
                    append_arch_box(verts, inds, {mx, yc + 13.8f, mz}, byaw, (off_r - off_l) + 0.8f, 0.75f, 0.75f, {0.78f, 0.80f, 0.84f}, 5.0f, 5.0f);
                    append_arch_box(verts, inds, {lx, yc + 14.6f, lz}, byaw, 0.5f, 0.5f, 0.5f, {1.0f, 0.18f, 0.14f}, 12.0f, 12.0f);
                    append_arch_box(verts, inds, {rxp, yc + 14.6f, rzp}, byaw, 0.5f, 0.5f, 0.5f, {1.0f, 0.18f, 0.14f}, 12.0f, 12.0f);
                    // Diagonal steel stay-cables fanning from pylon peaks down to the bridge deck!
                    const float tx = tan.x / l2, tz = tan.z / l2;
                    for (float span : {-10.5f, -5.5f, 5.5f, 10.5f}) {
                        append_cable_strut(verts, inds, {lx, yc + 13.4f, lz}, {lx + tx * span, yc + 0.9f, lz + tz * span}, 0.09f, {0.74f, 0.78f, 0.84f});
                        append_cable_strut(verts, inds, {rxp, yc + 13.4f, rzp}, {rxp + tx * span, yc + 0.9f, rzp + tz * span}, 0.09f, {0.74f, 0.78f, 0.84f});
                    }
                }
            }
        }
        for (std::size_t s = 0; s + 1 < pts.size(); ++s) {
            const uint32_t r0 = base + static_cast<uint32_t>(s) * 2u;
            inds.push_back(r0); inds.push_back(r0 + 2); inds.push_back(r0 + 1);
            inds.push_back(r0 + 1); inds.push_back(r0 + 2); inds.push_back(r0 + 3);
        }

        // Solid concrete retaining embankment skirts down into hillside slopes!
        if (emit_skirts) {
            auto add_skirt = [&](const std::vector<Vec3f>& edge_pts, float dir_sign) {
                const uint32_t sb = static_cast<uint32_t>(verts.size());
                const Vec3f wall_col{0.42f, 0.41f, 0.40f};
                for (std::size_t s = 0; s < edge_pts.size(); ++s) {
                    const Vec3f& p = edge_pts[s];
                    verts.push_back({p.x, p.y, p.z, dir_sign, 0.2f, 0.0f, wall_col.x, wall_col.y, wall_col.z, static_cast<float>(s), 0.0f, 2.0f});
                    verts.push_back({p.x, p.y - 4.2f, p.z, dir_sign, 0.2f, 0.0f, wall_col.x * 0.72f, wall_col.y * 0.72f, wall_col.z * 0.72f, static_cast<float>(s), 4.2f, 2.0f});
                }
                for (std::size_t s = 0; s + 1 < edge_pts.size(); ++s) {
                    const uint32_t r0 = sb + static_cast<uint32_t>(s) * 2u;
                    if (dir_sign > 0.0f) {
                        inds.push_back(r0); inds.push_back(r0 + 1); inds.push_back(r0 + 2);
                        inds.push_back(r0 + 1); inds.push_back(r0 + 3); inds.push_back(r0 + 2);
                    } else {
                        inds.push_back(r0); inds.push_back(r0 + 2); inds.push_back(r0 + 1);
                        inds.push_back(r0 + 1); inds.push_back(r0 + 2); inds.push_back(r0 + 3);
                    }
                }
            };
            add_skirt(left_edge, -1.0f);
            add_skirt(right_edge, 1.0f);
        }
    };

    // 2a. Roadway Ribbons, High-Radius Railways, Elevated Highway Viaducts, Rock-Cut Tunnel Portals, Quays & Traffic!
    uint32_t veh_counter = 1;
    for (const auto& edge : net.edges) {
        if (edge.samples.size() < 2 || edge.road_class == RoadClass::River) continue;
        const float hw = edge.width * 0.5f;
        const float sw = std::max(1.4f, edge.sidewalk_width);

        // HIGH-RADIUS RAILWAY / TRAMWAY CORRIDOR (Gravel ballast + timber sleepers + twin steel rails + catenary gantries + truss bridge!)
        if (edge.road_class == RoadClass::Rail && !edge.is_tunnel) {
            const std::size_t n = edge.samples.size();
            float mast_acc = 12.0f;
            for (std::size_t s = 0; s + 1 < n; ++s) {
                const Vec3f& p0 = edge.samples[s];
                const Vec3f& p1 = edge.samples[s + 1];
                const float dx = p1.x - p0.x, dz = p1.z - p0.z;
                const float slen = std::sqrt(dx * dx + dz * dz);
                if (slen < 0.2f) continue;
                const float tx = dx / slen, tz = dz / slen;
                const float rx = -tz, rz = tx;
                const float yaw = std::atan2(-tx, tz);
                const float mx = (p0.x + p1.x) * 0.5f;
                const float mz = (p0.z + p1.z) * 0.5f;
                const float gy = sample_ground(mx, mz, (p0.y + p1.y) * 0.5f);
                const float my = edge.is_bridge ? std::max((p0.y + p1.y) * 0.5f, gy + 1.5f) : (gy + 0.45f);

                // Crushed gravel ballast track bed
                append_arch_box(verts, inds, {mx, my - 0.15f, mz}, yaw, 5.2f, 0.65f, slen + 0.4f, {0.38f, 0.36f, 0.33f}, 2.0f, 2.0f);
                // Twin double-track metallic steel rails
                for (float tr : {-1.45f, -0.45f, 0.45f, 1.45f}) {
                    append_arch_box(verts, inds, {mx + rx * tr, my + 0.26f, mz + rz * tr}, yaw, 0.14f, 0.18f, slen + 0.2f, {0.62f, 0.64f, 0.68f}, 5.0f, 5.0f);
                }
                // Timber sleepers spaced every ~2.2m
                const int ties = std::max(1, static_cast<int>(slen / 2.4f));
                for (int ti = 0; ti < ties; ++ti) {
                    const float ft = (static_cast<float>(ti) + 0.5f) / static_cast<float>(ties);
                    const float sx = p0.x + dx * ft, sz = p0.z + dz * ft;
                    append_arch_box(verts, inds, {sx, my + 0.16f, sz}, yaw, 4.2f, 0.14f, 0.34f, {0.26f, 0.19f, 0.13f}, 5.0f, 5.0f);
                }
                // Steel-truss railway bridge girders & piers when spanning water/ravine!
                if (edge.is_bridge) {
                    for (float side : {-1.0f, 1.0f}) {
                        append_arch_box(verts, inds, {mx + rx * side * 2.75f, my + 2.1f, mz + rz * side * 2.75f}, yaw, 0.32f, 3.8f, slen + 0.3f, {0.26f, 0.29f, 0.33f}, 5.0f, 5.0f);
                        append_arch_box(verts, inds, {mx + rx * side * 2.75f, my + 4.0f, mz + rz * side * 2.75f}, yaw, 0.42f, 0.42f, slen + 0.3f, {0.24f, 0.27f, 0.31f}, 5.0f, 5.0f);
                    }
                    append_arch_box(verts, inds, {mx, my + 4.0f, mz}, yaw, 5.8f, 0.32f, 0.42f, {0.24f, 0.27f, 0.31f}, 5.0f, 5.0f);
                }
                // Overhead electrified railway catenary portal masts every 26m!
                mast_acc += slen;
                if (mast_acc >= 26.0f) {
                    mast_acc = 0.0f;
                    for (float side : {-1.0f, 1.0f}) {
                        append_arch_box(verts, inds, {mx + rx * side * 2.95f, my + 3.4f, mz + rz * side * 2.95f}, yaw, 0.24f, 6.8f, 0.24f, {0.32f, 0.34f, 0.37f}, 5.0f, 5.0f);
                    }
                    append_arch_box(verts, inds, {mx, my + 6.5f, mz}, yaw, 6.2f, 0.22f, 0.22f, {0.32f, 0.34f, 0.37f}, 5.0f, 5.0f);
                }
                out_bounds.expand({mx, my + 6.8f, mz});
            }
            continue;
        }

        // ROCK-CUT MOUNTAIN TUNNEL: preserve terrain above, render concrete arched portals at entry & exit!
        if (edge.is_tunnel) {
            auto emit_tunnel_portal = [&](const Vec3f& pt, float tx, float tz) {
                const float yaw = std::atan2(-tx, tz);
                const float py = std::min(pt.y, sample_ground(pt.x, pt.z, pt.y) - 0.5f);
                const float pw = edge.width + 6.5f;
                const float ph = 9.5f;
                // Reinforced concrete portal headwall & lintel arch
                append_arch_box(verts, inds, {pt.x, py + ph * 0.5f, pt.z}, yaw, pw, ph, 2.8f, {0.48f, 0.49f, 0.50f}, 2.0f, 2.0f);
                // Top parapet cornice over tunnel mouth
                append_arch_box(verts, inds, {pt.x, py + ph + 0.55f, pt.z}, yaw, pw + 1.4f, 1.1f, 3.4f, {0.38f, 0.39f, 0.41f}, 5.0f, 5.0f);
                // Dark recessed tunnel bore interior opening
                append_arch_box(verts, inds, {pt.x + tx * 0.6f, py + 3.4f, pt.z + tz * 0.6f}, yaw, edge.width + 0.6f, 6.4f, 3.2f, {0.03f, 0.03f, 0.04f}, 5.0f, 5.0f);
                // Warm orange sodium tunnel portal beacon lamps
                const float rx = -tz, rz = tx;
                for (float side : {-1.0f, 1.0f}) {
                    append_arch_box(verts, inds,
                                    {pt.x + rx * side * (hw + 1.2f) - tx * 1.45f, py + 6.8f, pt.z + rz * side * (hw + 1.2f) - tz * 1.45f},
                                    yaw, 0.9f, 0.55f, 0.55f, {1.0f, 0.62f, 0.18f}, 9.0f, 9.0f);
                }
                out_bounds.expand({pt.x, py + ph + 1.0f, pt.z});
            };
            const Vec3f& a0 = edge.samples.front();
            const Vec3f& a1 = edge.samples[1];
            const float l0 = std::max(1e-4f, std::sqrt((a1.x - a0.x) * (a1.x - a0.x) + (a1.z - a0.z) * (a1.z - a0.z)));
            emit_tunnel_portal(a0, (a1.x - a0.x) / l0, (a1.z - a0.z) / l0);

            const Vec3f& b1 = edge.samples.back();
            const Vec3f& b0 = edge.samples[edge.samples.size() - 2];
            const float l1 = std::max(1e-4f, std::sqrt((b1.x - b0.x) * (b1.x - b0.x) + (b1.z - b0.z) * (b1.z - b0.z)));
            emit_tunnel_portal(b1, (b0.x - b1.x) / l1, (b0.z - b1.z) / l1);
            continue;
        }

        // MULTI-LEVEL ELEVATED HIGHWAY VIADUCT & CURVED INTERCHANGE RAMPS (true 3D elevation + concrete box girder + Y-piers!)
        if (edge.is_elevated) {
            const std::size_t n = edge.samples.size();
            const float deck_hw = hw + 1.1f;
            float pier_dist = 14.0f;
            float arc = 0.0f;
            for (std::size_t s = 0; s + 1 < n; ++s) {
                const Vec3f& p0 = edge.samples[s];
                const Vec3f& p1 = edge.samples[s + 1];
                const float dx = p1.x - p0.x, dz = p1.z - p0.z;
                const float seg_len = std::sqrt(dx * dx + dz * dz);
                if (seg_len < 0.2f) continue;
                const float tx = dx / seg_len, tz = dz / seg_len;
                const float rx = -tz, rz = tx;
                const float mid_x = (p0.x + p1.x) * 0.5f;
                const float mid_y = (p0.y + p1.y) * 0.5f;
                const float mid_z = (p0.z + p1.z) * 0.5f;
                const float yaw = std::atan2(-tx, tz);

                // Elevated sloped asphalt deck quad (matId = 1)
                const uint32_t vb = static_cast<uint32_t>(verts.size());
                const Vec3f asph{0.15f, 0.16f, 0.18f};
                verts.push_back({p0.x - rx * hw, p0.y + 0.18f, p0.z - rz * hw, 0, 1, 0, asph.x, asph.y, asph.z, 0.0f, arc, 1.0f});
                verts.push_back({p0.x + rx * hw, p0.y + 0.18f, p0.z + rz * hw, 0, 1, 0, asph.x, asph.y, asph.z, 1.0f, arc, 1.0f});
                verts.push_back({p1.x - rx * hw, p1.y + 0.18f, p1.z - rz * hw, 0, 1, 0, asph.x, asph.y, asph.z, 0.0f, arc + seg_len, 1.0f});
                verts.push_back({p1.x + rx * hw, p1.y + 0.18f, p1.z + rz * hw, 0, 1, 0, asph.x, asph.y, asph.z, 1.0f, arc + seg_len, 1.0f});
                inds.push_back(vb); inds.push_back(vb + 2); inds.push_back(vb + 1);
                inds.push_back(vb + 1); inds.push_back(vb + 2); inds.push_back(vb + 3);

                arc += seg_len;

                // Reinforced concrete box-girder underside & twin Jersey safety barriers (matId = 2)
                append_arch_box(verts, inds, {mid_x, mid_y - 0.85f, mid_z}, yaw, deck_hw * 2.0f, 1.85f, seg_len + 0.65f, {0.56f, 0.56f, 0.58f}, 2.0f, 2.0f);
                for (float side : {-1.0f, 1.0f}) {
                    append_arch_box(verts, inds, {mid_x + rx * side * (hw + 0.55f), mid_y + 0.62f, mid_z + rz * side * (hw + 0.55f)},
                                    yaw, 0.72f, 1.15f, seg_len + 0.55f, {0.66f, 0.66f, 0.68f}, 2.0f, 2.0f);
                }

                // Heavy twin concrete Y-piers anchored deep into terrain every ~24m
                pier_dist += seg_len;
                if (pier_dist >= 24.0f) {
                    pier_dist = 0.0f;
                    const float gy = sample_ground(mid_x, mid_z, mid_y - 8.0f);
                    const float pier_h = (mid_y - 1.4f) - (gy - 3.5f);
                    if (pier_h > 2.0f) {
                        // Crosshead cap beam under girder + central twin reinforced columns
                        append_arch_box(verts, inds, {mid_x, mid_y - 2.1f, mid_z}, yaw, deck_hw * 1.75f, 1.4f, 2.2f, {0.50f, 0.51f, 0.53f}, 2.0f, 2.0f);
                        const float col_off = std::min(hw * 0.48f, 3.6f);
                        for (float side : {-1.0f, 1.0f}) {
                            append_arch_box(verts, inds,
                                            {mid_x + rx * side * col_off, (gy - 3.5f) + pier_h * 0.5f, mid_z + rz * side * col_off},
                                            yaw, 1.65f, pier_h, 1.85f, {0.48f, 0.49f, 0.51f}, 2.0f, 2.0f);
                        }
                        // Overhead highway twin lamp pole in median
                        append_arch_box(verts, inds, {mid_x, mid_y + 3.8f, mid_z}, yaw, 0.24f, 7.2f, 0.24f, {0.26f, 0.28f, 0.30f}, 5.0f, 5.0f);
                        append_arch_box(verts, inds, {mid_x, mid_y + 7.2f, mid_z}, yaw, 3.8f, 0.24f, 0.45f, {1.0f, 0.90f, 0.66f}, 9.0f, 9.0f);
                    }
                }
                // Highway traffic cruising along the elevated deck!
                if ((s % 5u) == 2u) {
                    ++veh_counter;
                    const float lane_dir = (veh_counter % 2u == 0u) ? 1.0f : -1.0f;
                    const float lane_off = lane_dir * std::max(1.8f, hw * 0.46f);
                    const float car_yaw = std::atan2(-(tx * lane_dir), tz * lane_dir);
                    append_3d_vehicle(verts, inds, {mid_x + rx * lane_off, mid_y + 0.20f, mid_z + rz * lane_off}, car_yaw, veh_counter);
                }
                out_bounds.expand({mid_x, mid_y + 7.5f, mid_z});
            }
            continue;
        }

        // Asphalt roadway with automatic 3D bridges over water (matId = 1)
        emit_ribbon(edge.samples, -hw, hw, 0.55f, 1.0f, {0.16f, 0.17f, 0.19f}, false, true);
        // Raised concrete sidewalks left & right with retaining skirts (matId = 2)
        emit_ribbon(edge.samples, -(hw + sw), -hw, 0.72f, 2.0f, {0.58f, 0.57f, 0.55f}, true);
        emit_ribbon(edge.samples, hw, hw + sw, 0.72f, 2.0f, {0.58f, 0.57f, 0.55f}, true);

        const float edge_len = edge.compute_length();
        // Crisp white Zebra Crosswalks near both ends of every urban road!
        if (edge_len > 22.0f) {
            auto emit_crosswalk = [&](const Vec3f& pt, float tx, float tz) {
                const float yaw = std::atan2(-tx, tz);
                const float rx = -tz, rz = tx;
                const float yc = std::max({sample_ground(pt.x, pt.z, pt.y),
                                           sample_ground(pt.x + rx * hw, pt.z + rz * hw, pt.y),
                                           sample_ground(pt.x - rx * hw, pt.z - rz * hw, pt.y)}) + 0.60f;
                const int stripes = std::max(4, static_cast<int>(edge.width / 1.35f));
                for (int k = 0; k < stripes; ++k) {
                    const float frac = (static_cast<float>(k) + 0.5f) / static_cast<float>(stripes) - 0.5f;
                    const float off = frac * (edge.width - 1.4f);
                    append_arch_box(verts, inds, {pt.x + rx * off, yc, pt.z + rz * off},
                                    yaw, 0.55f, 0.05f, 2.6f, {0.88f, 0.89f, 0.90f}, 10.0f, 10.0f);
                }
            };
            const Vec3f& a0 = edge.samples.front();
            const Vec3f& a1 = edge.samples[1];
            const float l0 = std::max(1e-4f, std::sqrt((a1.x - a0.x) * (a1.x - a0.x) + (a1.z - a0.z) * (a1.z - a0.z)));
            const float tx0 = (a1.x - a0.x) / l0, tz0 = (a1.z - a0.z) / l0;
            emit_crosswalk({a0.x + tx0 * (hw + 4.2f), a0.y, a0.z + tz0 * (hw + 4.2f)}, tx0, tz0);

            const Vec3f& b1 = edge.samples.back();
            const Vec3f& b0 = edge.samples[edge.samples.size() - 2];
            const float l1 = std::max(1e-4f, std::sqrt((b1.x - b0.x) * (b1.x - b0.x) + (b1.z - b0.z) * (b1.z - b0.z)));
            const float tx1 = (b1.x - b0.x) / l1, tz1 = (b1.z - b0.z) / l1;
            emit_crosswalk({b1.x - tx1 * (hw + 4.2f), b1.y, b1.z - tz1 * (hw + 4.2f)}, tx1, tz1);
        }

        // Realistic 3D City Traffic (Cars, Yellow Taxis, Vans & Buses driving in right-hand lanes!)
        if (edge_len > 30.0f) {
            const int num_cars = std::clamp(static_cast<int>(edge_len / 38.0f), 1, 6);
            for (int ci = 0; ci < num_cars; ++ci) {
                ++veh_counter;
                const float jitter = hash_unit_f32(5050u, veh_counter, 1u) * 0.14f - 0.07f;
                const float t = std::clamp((static_cast<float>(ci) + 0.5f) / static_cast<float>(num_cars) + jitter, 0.16f, 0.84f);
                const float fseg = t * static_cast<float>(edge.samples.size() - 1);
                const std::size_t s0 = std::min<std::size_t>(static_cast<std::size_t>(fseg), edge.samples.size() - 2);
                const float sf = fseg - static_cast<float>(s0);
                const Vec3f& p0 = edge.samples[s0];
                const Vec3f& p1 = edge.samples[s0 + 1];
                const Vec3f pc{p0.x + (p1.x - p0.x) * sf, p0.y + (p1.y - p0.y) * sf, p0.z + (p1.z - p0.z) * sf};
                const float dlen = std::max(1e-4f, std::sqrt((p1.x - p0.x) * (p1.x - p0.x) + (p1.z - p0.z) * (p1.z - p0.z)));
                const float tx = (p1.x - p0.x) / dlen, tz = (p1.z - p0.z) / dlen;
                const float rx = -tz, rz = tx;
                const float lane_dir = (veh_counter % 2u == 0u) ? 1.0f : -1.0f;
                const float lane_off = lane_dir * std::max(1.8f, hw * 0.48f);
                const float vx = pc.x + rx * lane_off;
                const float vz = pc.z + rz * lane_off;
                const float vy = std::max({sample_ground(pc.x, pc.z, pc.y),
                                           sample_ground(pc.x + rx * hw, pc.z + rz * hw, pc.y),
                                           sample_ground(pc.x - rx * hw, pc.z - rz * hw, pc.y)}) + 0.57f;
                // Car local +Z points along travel direction (tx * lane_dir, tz * lane_dir)
                const float car_yaw = std::atan2(-(tx * lane_dir), tz * lane_dir);
                append_3d_vehicle(verts, inds, {vx, vy, vz}, car_yaw, veh_counter);
            }
        }
    }

    // 2b. Sculpted Arterial Roundabouts & Solid Paved Asphalt Intersection Pads!
    struct Junction { int degree = 0; float max_half_width = 0.0f; };
    std::unordered_map<uint32_t, Junction> junctions;
    junctions.reserve(net.nodes.size());
    for (const auto& edge : net.edges) {
        if (edge.road_class == RoadClass::River || edge.road_class == RoadClass::Rail || edge.is_elevated || edge.is_tunnel) continue;
        const auto touch = [&](uint32_t node_id) {
            Junction& j = junctions[node_id];
            ++j.degree;
            j.max_half_width = std::max(j.max_half_width, edge.width * 0.5f);
        };
        touch(edge.start_node);
        if (edge.end_node != edge.start_node) touch(edge.end_node);
    }
    for (const auto& node : net.nodes) {
        const auto junction = junctions.find(node.id);
        const int road_deg = junction == junctions.end() ? 0 : junction->second.degree;
        const float max_hw = junction == junctions.end() ? 0.0f : junction->second.max_half_width;
        if (road_deg < 2 || max_hw < 1.0f) continue;

        const float rad = node.is_roundabout ? std::max(max_hw + 6.5f, node.roundabout_radius_m) : (max_hw + 2.4f);
        float yc = sample_ground(node.position.x, node.position.z, node.position.y);
        constexpr int kN = 16;
        for (int k = 0; k < kN; ++k) {
            const float a = static_cast<float>(k) * 6.2831853f / static_cast<float>(kN);
            yc = std::max(yc, sample_ground(node.position.x + std::cos(a) * rad, node.position.z + std::sin(a) * rad, node.position.y));
        }
        yc += 0.59f; // Just above incoming asphalt ribbons so crossroads fuse seamlessly!

        const uint32_t c_idx = static_cast<uint32_t>(verts.size());
        const Vec3f asph{0.15f, 0.16f, 0.18f};
        verts.push_back({node.position.x, yc, node.position.z, 0, 1, 0, asph.x, asph.y, asph.z, 0.5f, 0.5f, 10.0f});
        for (int k = 0; k <= kN; ++k) {
            const float a = static_cast<float>(k) * 6.2831853f / static_cast<float>(kN);
            const float px = node.position.x + std::cos(a) * rad;
            const float pz = node.position.z + std::sin(a) * rad;
            verts.push_back({px, yc, pz, 0, 1, 0, asph.x, asph.y, asph.z, 0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a), 10.0f});
        }
        for (int k = 0; k < kN; ++k) {
            inds.push_back(c_idx);
            inds.push_back(c_idx + 1u + static_cast<uint32_t>(k + 1));
            inds.push_back(c_idx + 1u + static_cast<uint32_t>(k));
        }

        // Sculpted Central Landscaped Roundabout Island + Stone Curb Ring + Monument Obelisk + Trees!
        if (node.is_roundabout) {
            const float isl_r = std::max(4.5f, rad * 0.48f);
            // Stone curb apron + lush green central grass lawn
            const uint32_t g_idx = static_cast<uint32_t>(verts.size());
            verts.push_back({node.position.x, yc + 0.42f, node.position.z, 0, 1, 0, 0.18f, 0.42f, 0.14f, 0.5f, 0.5f, 7.0f});
            for (int k = 0; k <= kN; ++k) {
                const float a = static_cast<float>(k) * 6.2831853f / static_cast<float>(kN);
                verts.push_back({node.position.x + std::cos(a) * isl_r, yc + 0.36f, node.position.z + std::sin(a) * isl_r,
                                 0, 1, 0, 0.20f, 0.44f, 0.15f, 0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a), 7.0f});
            }
            for (int k = 0; k < kN; ++k) {
                inds.push_back(g_idx);
                inds.push_back(g_idx + 1u + static_cast<uint32_t>(k + 1));
                inds.push_back(g_idx + 1u + static_cast<uint32_t>(k));
            }
            // Carved stone pedestal & classical obelisk monument in center of the roundabout
            append_arch_box(verts, inds, {node.position.x, yc + 0.9f, node.position.z}, 0.0f, 3.2f, 1.4f, 3.2f, {0.76f, 0.74f, 0.70f}, 2.0f, 2.0f);
            append_arch_box(verts, inds, {node.position.x, yc + 4.0f, node.position.z}, 0.0f, 1.2f, 5.2f, 1.2f, {0.84f, 0.81f, 0.75f}, 2.0f, 2.0f);
            append_arch_box(verts, inds, {node.position.x, yc + 6.9f, node.position.z}, 0.0f, 0.55f, 0.85f, 0.55f, {0.98f, 0.82f, 0.32f}, 9.0f, 9.0f);
            append_boulevard_tree(verts, inds, {node.position.x + isl_r * 0.55f, yc + 0.38f, node.position.z}, node.id * 7u + 1u, false);
            append_boulevard_tree(verts, inds, {node.position.x - isl_r * 0.55f, yc + 0.38f, node.position.z}, node.id * 7u + 2u, false);
        }
    }
}

// Smooth 3D Reflective Water Mesh over Lakes & Rivers (matId = 6)
void append_3d_water_surface(std::vector<Vertex3D>& verts,
                             std::vector<uint32_t>& inds,
                             const Heightfield& hf,
                             const std::vector<float>& heights,
                             const std::vector<float>& water_mask,
                             const std::vector<float>* water_depth) {
    const uint32_t W = hf.width, H = hf.height;
    const float cx = hf.cell_size_x(), cz = hf.cell_size_z();
    for (uint32_t y = 0; y + 1 < H; ++y) {
        for (uint32_t x = 0; x + 1 < W; ++x) {
            const std::size_t i00 = static_cast<std::size_t>(y) * W + x;
            const std::size_t i10 = i00 + 1;
            const std::size_t i01 = i00 + W;
            const std::size_t i11 = i01 + 1;
            const float m_max = std::max({water_mask[i00], water_mask[i10], water_mask[i01], water_mask[i11]});
            if (m_max < 0.08f) continue;

            auto w_elev = [&](std::size_t idx) -> float {
                const float d = water_depth ? (*water_depth)[idx] : (water_mask[idx] * 2.5f);
                return heights[idx] + std::max(0.18f, d);
            };
            auto w_dep = [&](std::size_t idx) -> float {
                const float d = water_depth ? (*water_depth)[idx] : (water_mask[idx] * 2.5f);
                return std::clamp(d / 6.0f, 0.0f, 1.0f);
            };
            const float wx0 = static_cast<float>(x) * cx;
            const float wx1 = static_cast<float>(x + 1) * cx;
            const float wz0 = static_cast<float>(y) * cz;
            const float wz1 = static_cast<float>(y + 1) * cz;
            const uint32_t b = static_cast<uint32_t>(verts.size());
            verts.push_back({wx0, w_elev(i00), wz0, 0, 1, 0, 0.1f, 0.4f, 0.6f, w_dep(i00), 0.0f, 6.0f});
            verts.push_back({wx1, w_elev(i10), wz0, 0, 1, 0, 0.1f, 0.4f, 0.6f, w_dep(i10), 0.0f, 6.0f});
            verts.push_back({wx1, w_elev(i11), wz1, 0, 1, 0, 0.1f, 0.4f, 0.6f, w_dep(i11), 0.0f, 6.0f});
            verts.push_back({wx0, w_elev(i01), wz1, 0, 1, 0, 0.1f, 0.4f, 0.6f, w_dep(i01), 0.0f, 6.0f});
            inds.push_back(b); inds.push_back(b + 3); inds.push_back(b + 1);
            inds.push_back(b + 1); inds.push_back(b + 3); inds.push_back(b + 2);
        }
    }
}

} // namespace

// Space-Colonization / L-System Multi-Branched Organic Tree Prototype for GPU Indirect Instancing!
void build_tree_prototype_mesh(std::vector<Vertex3D>& verts, std::vector<uint32_t>& inds) {
    auto add_branch = [&](const Vec3f& a, const Vec3f& b, float r0, float r1) {
        Vec3f axis = b - a;
        const float al = std::max(1e-4f, std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z));
        axis = axis * (1.0f / al);
        Vec3f ref = (std::abs(axis.y) < 0.9f) ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0};
        Vec3f u = normalize(cross3(axis, ref));
        Vec3f v = cross3(axis, u);
        constexpr int kSides = 5;
        const uint32_t vb = static_cast<uint32_t>(verts.size());
        const Vec3f bark{0.34f, 0.22f, 0.14f};
        for (int k = 0; k <= kSides; ++k) {
            const float ang = static_cast<float>(k) * 6.2831853f / static_cast<float>(kSides);
            const Vec3f rad = u * std::cos(ang) + v * std::sin(ang);
            const Vec3f p0 = a + rad * r0;
            const Vec3f p1 = b + rad * r1;
            verts.push_back({p0.x, p0.y, p0.z, rad.x, rad.y, rad.z, bark.x, bark.y, bark.z, 0.0f, 0.0f, 7.0f});
            verts.push_back({p1.x, p1.y, p1.z, rad.x, rad.y, rad.z, bark.x * 0.9f, bark.y * 0.9f, bark.z * 0.9f, 1.0f, 1.0f, 7.0f});
        }
        for (int k = 0; k < kSides; ++k) {
            const uint32_t i0 = vb + static_cast<uint32_t>(k * 2);
            inds.push_back(i0); inds.push_back(i0 + 2); inds.push_back(i0 + 1);
            inds.push_back(i0 + 1); inds.push_back(i0 + 2); inds.push_back(i0 + 3);
        }
    };

    // 1. Curved multi-segment woody trunk with organic root flare
    add_branch({0.0f, -0.3f, 0.0f}, {0.14f, 2.2f, 0.08f}, 0.56f, 0.36f);
    add_branch({0.14f, 2.2f, 0.08f}, {-0.08f, 4.8f, -0.10f}, 0.36f, 0.24f);
    add_branch({-0.08f, 4.8f, -0.10f}, {0.04f, 7.6f, 0.04f}, 0.24f, 0.12f);

    // 2. 6 radiating primary limbs + layered organic foliage canopy clusters!
    const Vec3f limb_tips[6] = {
        { 2.1f, 5.8f,  0.8f}, {-2.0f, 6.1f,  0.9f}, { 0.4f, 6.4f, -2.2f},
        {-1.5f, 7.8f, -1.3f}, { 1.6f, 8.2f, -0.9f}, { 0.1f, 10.6f, 0.2f},
    };
    const Vec3f limb_bases[6] = {
        {0.10f, 3.1f, 0.04f}, {0.02f, 3.6f, 0.02f}, {-0.04f, 4.2f, -0.06f},
        {-0.06f, 5.4f, -0.08f}, {-0.02f, 5.8f, -0.04f}, {0.02f, 7.4f, 0.02f},
    };
    for (int i = 0; i < 6; ++i) {
        add_branch(limb_bases[i], limb_tips[i], 0.22f - i * 0.02f, 0.07f);
        const float cr = (i == 5) ? 2.15f : (2.35f - i * 0.12f);
        const float shade = 0.78f + static_cast<float>(i) * 0.055f;
        append_foliage_cluster(verts, inds, limb_tips[i], cr, cr * 0.82f, cr, {shade, shade * 1.04f, shade * 0.96f}, 7.0f);
    }
    // Lower mid-crown lush fill
    append_foliage_cluster(verts, inds, {0.0f, 7.2f, 0.4f}, 2.65f, 2.10f, 2.65f, {0.88f, 0.94f, 0.86f}, 7.0f);
}

namespace {

// World height of the section plane. The slider counts from the ground floor of the lowest building, or from the
// lowest point of a scene without buildings.
std::optional<float> section_plane(const GeometryContainer& geo, float section_height_m) {
    if (!(section_height_m > 0.0f)) return std::nullopt;
    const auto ground = Vulkan3DRenderer::section_base(geo);
    return ground ? std::optional(*ground + section_height_m) : std::nullopt;
}

void build_scene_geometry(const GeometryContainer& geo,
                          const graph::EvalContext& ctx,
                          const SceneBuildOptions& options,
                          std::optional<float> section_y,
                          SceneMesh& scene) {
    auto& verts = scene.verts;
    auto& inds = scene.inds;
    auto& out_bounds = scene.bounds;
    const uint32_t terrain_stride = options.terrain_stride;
    FloatColumnPtr resolved_hcol;

    // 1. Full-Resolution Heightfield Terrain Mesh (matId = 0) + True 3D Reflective Water Surface (matId = 6)
    if (geo.heightfield && !geo.heightfield->empty()) {
        const auto& hf = *geo.heightfield;
        if (auto hcol = graph::resolve_heightfield_cpu(hf, "height", ctx)) {
            resolved_hcol = hcol;
            auto water_mask = hf.layer("water_mask");
            auto water_depth = hf.layer("water_depth");
            auto snow_mask = hf.layer("snow_mask");
            auto flow_col = hf.layer("flow");
            auto urban_mask = hf.layer("urban_mask");
            auto crop_mask = hf.layer("crop_mask");
            auto bedrock_mask = hf.layer("bedrock_mask");
            const auto it_season = geo.metadata.find("biome_season");
            const bool is_winter = (it_season != geo.metadata.end() && it_season->second == "3");
            const auto stats = hf.compute_stats("height");
            const float inv_span = 1.0f / std::max(1e-3f, stats.max_value - stats.min_value);
            auto tmesh = io::heightfield_to_polymesh(hf, *hcol, std::max(1u, terrain_stride));
            const uint32_t base = static_cast<uint32_t>(verts.size());
            const auto& pos = *tmesh->positions;
            const auto& nrm = *tmesh->normals;
            verts.resize(verts.size() + pos.size());
            parallel_for(0, pos.size(), 16384, [&](std::size_t first, std::size_t last) {
                for (std::size_t i = first; i < last; ++i) {
                    const float norm_h = std::clamp((pos[i].y - stats.min_value) * inv_span, 0.0f, 1.0f);
                    const uint32_t gx = static_cast<uint32_t>(std::clamp(pos[i].x / hf.world_size_x, 0.0f, 1.0f) * static_cast<float>(hf.width - 1u));
                    const uint32_t gy = static_cast<uint32_t>(std::clamp(pos[i].z / hf.world_size_z, 0.0f, 1.0f) * static_cast<float>(hf.height - 1u));
                    const std::size_t gidx = static_cast<std::size_t>(gy) * hf.width + gx;
                    const auto at = [gidx](const FloatColumnPtr& layer) {
                        return layer && gidx < layer->size() ? (*layer)[gidx] : 0.0f;
                    };
                    const float wm = at(water_mask), um = at(urban_mask);
                    const Vec3f c = terrain_color(norm_h, stats.max_value, nrm[i].y, wm, at(snow_mask), at(flow_col), um,
                                                  is_winter, at(crop_mask), at(bedrock_mask), pos[i].x, pos[i].z);
                    // Switch dense downtown/commercial block ground to crisp paved stone tile grid (matId = 2)!
                    const float t_mat = (um > 0.36f && wm < 0.02f && !is_winter && nrm[i].y > 0.78f) ? 2.0f : 0.0f;
                    verts[base + i] = {pos[i].x, pos[i].y, pos[i].z, nrm[i].x, nrm[i].y, nrm[i].z,
                                       c.x, c.y, c.z, pos[i].x, pos[i].z, t_mat};
                }
            });
            for (const auto& p : pos) out_bounds.expand(p);
            inds.reserve(inds.size() + tmesh->indices->size());
            for (uint32_t id : *tmesh->indices) inds.push_back(base + id);

            // Geological Bedrock Diorama Skirt on the 4 outer edges of the terrain slice
            {
                const float base_y = stats.min_value - 22.0f;
                const Vec3f rock_top{0.20f, 0.20f, 0.22f}, rock_bot{0.11f, 0.11f, 0.13f};
                const uint32_t W = hf.width, H = hf.height;
                const float cx = hf.cell_size_x(), cz = hf.cell_size_z();
                auto emit_edge_skirt = [&](auto get_pt, uint32_t count, const Vec3f& n_out, bool flip) {
                    const uint32_t sb = static_cast<uint32_t>(verts.size());
                    for (uint32_t k = 0; k < count; ++k) {
                        const Vec3f p = get_pt(k);
                        verts.push_back({p.x, p.y, p.z, n_out.x, n_out.y, n_out.z, rock_top.x, rock_top.y, rock_top.z, static_cast<float>(k), p.y, 0.0f});
                        verts.push_back({p.x, base_y, p.z, n_out.x, n_out.y, n_out.z, rock_bot.x, rock_bot.y, rock_bot.z, static_cast<float>(k), base_y, 0.0f});
                    }
                    for (uint32_t k = 0; k + 1 < count; ++k) {
                        const uint32_t r0 = sb + k * 2u;
                        if (!flip) {
                            inds.push_back(r0); inds.push_back(r0 + 1); inds.push_back(r0 + 2);
                            inds.push_back(r0 + 1); inds.push_back(r0 + 3); inds.push_back(r0 + 2);
                        } else {
                            inds.push_back(r0); inds.push_back(r0 + 2); inds.push_back(r0 + 1);
                            inds.push_back(r0 + 1); inds.push_back(r0 + 2); inds.push_back(r0 + 3);
                        }
                    }
                };
                emit_edge_skirt([&](uint32_t x) -> Vec3f { return {x * cx, (*hcol)[x], 0.0f}; }, W, {0, 0, -1}, false);
                emit_edge_skirt([&](uint32_t x) -> Vec3f { return {x * cx, (*hcol)[static_cast<std::size_t>(H - 1) * W + x], (H - 1) * cz}; }, W, {0, 0, 1}, true);
                emit_edge_skirt([&](uint32_t y) -> Vec3f { return {0.0f, (*hcol)[static_cast<std::size_t>(y) * W], y * cz}; }, H, {-1, 0, 0}, true);
                emit_edge_skirt([&](uint32_t y) -> Vec3f { return {(W - 1) * cx, (*hcol)[static_cast<std::size_t>(y) * W + (W - 1)], y * cz}; }, H, {1, 0, 0}, false);
            }

            // Real 3D Reflective Water Surface Mesh over Lakes & Rivers!
            if (water_mask) {
                append_3d_water_surface(verts, inds, hf, *hcol, *water_mask, water_depth.get());
            }
        }
    }

    // 2. Crisp 3D Asphalt Roads & Raised Concrete Sidewalks (matId = 1 & 2)
    if (geo.curves && !geo.curves->empty()) {
        append_3d_road_network(verts, inds, *geo.curves, geo.heightfield.get(), resolved_hcol.get(), out_bounds);
    }

    // 3. Rich 5-Archetype Architectural City Buildings + Paved Urban Plazas + 3D Balconies + Street Furniture!
    if (geo.city && !geo.city->empty()) {
        const bool in_mesh = mesh_shows_buildings(geo);
        // Render every building faithfully from its generated CityLayout zone, civic landmark, CGA rules & shape!
        for (const auto& b : geo.city->buildings) {
            if (b.is_destroyed || in_mesh) continue;
            const float h = static_cast<float>(b.floors) * b.floor_height_m;
            if (section_y) {
                if (*section_y <= b.center.y) continue;
                if (b.civic_kind == CivicLandmarkKind::None && *section_y < b.center.y + h) {
                    append_building_interior(scene, b, *section_y);
                    continue;
                }
            }
            const float foundation_drop = 6.5f;

            // CIVIC MONUMENTS & ICONIC HERO LANDMARKS (Cathedral, Grand Train Station, Floodlit Stadium, Crane Construction Site!)
            if (b.civic_kind != CivicLandmarkKind::None) {
                append_arch_box(verts, inds, {b.center.x, b.center.y - foundation_drop * 0.5f + 0.35f, b.center.z},
                                b.yaw_rad, b.width_m + 5.0f, foundation_drop + 0.7f, b.depth_m + 5.0f, {0.56f, 0.55f, 0.52f}, 2.0f, 2.0f);
                if (b.civic_kind == CivicLandmarkKind::Cathedral) {
                    const Vec3f stone{0.86f, 0.82f, 0.74f}, roof_c{0.18f, 0.36f, 0.32f};
                    // Main gothic limestone nave + cruciform transept
                    append_arch_box(verts, inds, {b.center.x, b.center.y + 9.0f, b.center.z}, b.yaw_rad, b.width_m * 0.72f, 18.0f, b.depth_m, stone, 3.0f, 5.0f);
                    append_arch_box(verts, inds, {b.center.x, b.center.y + 8.5f, b.center.z}, b.yaw_rad, b.width_m * 1.15f, 17.0f, b.depth_m * 0.38f, stone, 3.0f, 5.0f);
                    // Twin soaring Gothic belfry towers + oxidized copper spires at front facade!
                    for (float sx : {-1.0f, 1.0f}) {
                        const Vec3f tp = b.local_to_world({sx * b.width_m * 0.30f, 15.0f, b.depth_m * 0.36f});
                        append_arch_box(verts, inds, tp, b.yaw_rad, 5.2f, 30.0f, 5.2f, stone, 3.0f, 5.0f);
                        append_arch_box(verts, inds, {tp.x, b.center.y + 34.0f, tp.z}, b.yaw_rad, 3.6f, 8.5f, 3.6f, roof_c, 5.0f, 5.0f);
                        append_arch_box(verts, inds, {tp.x, b.center.y + 41.0f, tp.z}, b.yaw_rad, 1.4f, 6.5f, 1.4f, roof_c, 5.0f, 5.0f);
                    }
                    // Illuminated stained-glass rose window on central west portal
                    const Vec3f rp = b.local_to_world({0.0f, 11.5f, b.depth_m * 0.51f});
                    append_arch_box(verts, inds, rp, b.yaw_rad, 4.4f, 4.4f, 0.45f, {0.98f, 0.76f, 0.32f}, 9.0f, 9.0f);
                    out_bounds.expand({b.center.x, b.center.y + 45.0f, b.center.z});
                } else if (b.civic_kind == CivicLandmarkKind::TrainStation) {
                    // Belle-Epoque stone headhouse + illuminated station clock tower + arched glass barrel-vault train shed!
                    append_arch_box(verts, inds, b.local_to_world({0.0f, 5.5f, b.depth_m * 0.25f}), b.yaw_rad, b.width_m, 11.0f, b.depth_m * 0.45f, {0.84f, 0.78f, 0.68f}, 3.0f, 5.0f);
                    // Arched blue-glass & steel train hall canopy
                    append_arch_box(verts, inds, b.local_to_world({0.0f, 6.8f, -b.depth_m * 0.22f}), b.yaw_rad, b.width_m * 0.96f, 9.5f, b.depth_m * 0.62f, {0.34f, 0.56f, 0.74f}, 4.0f, 4.0f);
                    append_arch_box(verts, inds, b.local_to_world({0.0f, 12.2f, -b.depth_m * 0.22f}), b.yaw_rad, b.width_m * 0.72f, 2.2f, b.depth_m * 0.64f, {0.42f, 0.64f, 0.80f}, 4.0f, 4.0f);
                    // Clock tower rising above entrance portico
                    const Vec3f ct = b.local_to_world({0.0f, 14.5f, b.depth_m * 0.35f});
                    append_arch_box(verts, inds, ct, b.yaw_rad, 4.8f, 14.0f, 4.8f, {0.86f, 0.80f, 0.70f}, 2.0f, 5.0f);
                    append_arch_box(verts, inds, {ct.x, ct.y + 3.0f, ct.z}, b.yaw_rad, 5.1f, 2.4f, 5.1f, {1.0f, 0.90f, 0.55f}, 9.0f, 9.0f);
                    out_bounds.expand({b.center.x, b.center.y + 23.0f, b.center.z});
                } else if (b.civic_kind == CivicLandmarkKind::Stadium) {
                    // Open-air Sports Stadium: terraced white concrete bowl + emerald pitch + 4 glowing floodlight towers!
                    append_arch_box(verts, inds, {b.center.x, b.center.y + 0.9f, b.center.z}, b.yaw_rad, b.width_m * 0.78f, 0.4f, b.depth_m * 0.74f, {0.14f, 0.52f, 0.16f}, 7.0f, 7.0f);
                    // 4 tiered grandstand walls encircling the pitch
                    const float sh = 9.5f;
                    append_arch_box(verts, inds, b.local_to_world({0.0f, sh * 0.5f,  b.depth_m * 0.42f}), b.yaw_rad, b.width_m, sh, 4.2f, {0.78f, 0.79f, 0.82f}, 2.0f, 5.0f);
                    append_arch_box(verts, inds, b.local_to_world({0.0f, sh * 0.5f, -b.depth_m * 0.42f}), b.yaw_rad, b.width_m, sh, 4.2f, {0.78f, 0.79f, 0.82f}, 2.0f, 5.0f);
                    append_arch_box(verts, inds, b.local_to_world({ b.width_m * 0.44f, sh * 0.45f, 0.0f}), b.yaw_rad, 4.2f, sh * 0.9f, b.depth_m * 0.80f, {0.74f, 0.76f, 0.80f}, 2.0f, 5.0f);
                    append_arch_box(verts, inds, b.local_to_world({-b.width_m * 0.44f, sh * 0.45f, 0.0f}), b.yaw_rad, 4.2f, sh * 0.9f, b.depth_m * 0.80f, {0.74f, 0.76f, 0.80f}, 2.0f, 5.0f);
                    // 4 towering stadium floodlight masts with bright LED banks
                    for (float sx : {-1.0f, 1.0f}) {
                        for (float sz : {-1.0f, 1.0f}) {
                            const Vec3f fm = b.local_to_world({sx * b.width_m * 0.46f, 13.5f, sz * b.depth_m * 0.44f});
                            append_arch_box(verts, inds, fm, b.yaw_rad, 0.7f, 24.0f, 0.7f, {0.36f, 0.38f, 0.42f}, 5.0f, 5.0f);
                            append_arch_box(verts, inds, {fm.x, b.center.y + 25.5f, fm.z}, b.yaw_rad, 3.6f, 1.8f, 0.9f, {0.98f, 0.98f, 1.0f}, 9.0f, 9.0f);
                        }
                    }
                    out_bounds.expand({b.center.x, b.center.y + 27.0f, b.center.z});
                } else {
                    // Active High-Rise Construction Site: exposed concrete floor slabs + structural core + Towering Yellow 3D Tower Crane!
                    append_arch_box(verts, inds, {b.center.x, b.center.y + h * 0.5f, b.center.z}, b.yaw_rad, b.width_m * 0.35f, h, b.depth_m * 0.35f, {0.58f, 0.57f, 0.55f}, 2.0f, 2.0f);
                    for (uint32_t fl = 1; fl <= b.floors; ++fl) {
                        const float fy = b.center.y + static_cast<float>(fl) * b.floor_height_m;
                        append_arch_box(verts, inds, {b.center.x, fy, b.center.z}, b.yaw_rad, b.width_m * 0.88f, 0.45f, b.depth_m * 0.88f, {0.62f, 0.61f, 0.59f}, 2.0f, 2.0f);
                    }
                    // Towering Bright Yellow 3D Tower Crane with counterweight & 26m horizontal jib!
                    const Vec3f crane_col{0.94f, 0.74f, 0.10f};
                    const float mast_h = h + 18.0f;
                    const Vec3f cm = b.local_to_world({b.width_m * 0.35f, mast_h * 0.5f, b.depth_m * 0.35f});
                    append_arch_box(verts, inds, cm, b.yaw_rad, 1.45f, mast_h, 1.45f, crane_col, 5.0f, 5.0f);
                    // Horizontal crane jib boom + counterweight block + dangling hook cable + red aviation beacon
                    const Vec3f jib_p = b.local_to_world({b.width_m * 0.35f - 6.0f, mast_h - 1.2f, b.depth_m * 0.35f});
                    append_arch_box(verts, inds, jib_p, b.yaw_rad, 28.0f, 1.25f, 1.25f, crane_col, 5.0f, 5.0f);
                    append_arch_box(verts, inds, b.local_to_world({b.width_m * 0.35f + 8.5f, mast_h - 1.2f, b.depth_m * 0.35f}), b.yaw_rad, 3.2f, 2.2f, 2.2f, {0.32f, 0.33f, 0.35f}, 5.0f, 5.0f);
                    append_arch_box(verts, inds, {cm.x, b.center.y + mast_h + 1.8f, cm.z}, b.yaw_rad, 0.6f, 0.6f, 0.6f, {1.0f, 0.14f, 0.10f}, 9.0f, 9.0f);
                    out_bounds.expand({cm.x, b.center.y + mast_h + 3.0f, cm.z});
                }
                continue;
            }

            append_building_shell(scene, b);
        }

        // 3b. Urban Street Furniture (3D Glowing Streetlamps, Timber Benches & Lush Deciduous Boulevard Trees!)
        uint32_t prop_idx = 0;
        for (const auto& prop : geo.city->street_props) {
            ++prop_idx;
            const Vec3f& wp = prop.world_pos;
            if (prop.kind == "streetlamp") {
                // Slim dark cast-iron pole + cantilever arm + glowing warm LED lantern (matId = 9)
                append_arch_box(verts, inds, {wp.x, wp.y + 3.2f, wp.z},
                                prop.yaw_rad, 0.22f, 6.4f, 0.22f, {0.16f, 0.17f, 0.20f}, 5.0f, 5.0f);
                const float c = std::cos(prop.yaw_rad), s = std::sin(prop.yaw_rad);
                const Vec3f arm_p{wp.x - s * 0.85f, wp.y + 6.3f, wp.z + c * 0.85f};
                append_arch_box(verts, inds, arm_p, prop.yaw_rad, 0.16f, 0.16f, 1.8f, {0.16f, 0.17f, 0.20f}, 5.0f, 5.0f);
                const Vec3f lamp_p{wp.x - s * 1.55f, wp.y + 6.15f, wp.z + c * 1.55f};
                append_arch_box(verts, inds, lamp_p, prop.yaw_rad, 0.45f, 0.28f, 0.55f, {1.0f, 0.88f, 0.58f}, 9.0f, 9.0f);
            } else if (prop.kind == "bench") {
                append_arch_box(verts, inds, {wp.x, wp.y + 0.55f, wp.z},
                                prop.yaw_rad, 1.8f, 0.48f, 0.65f, {0.42f, 0.27f, 0.15f}, 5.0f, 5.0f);
            } else {
                // Sculpted Deciduous Street Tree in raised stone sidewalk planter!
                append_boulevard_tree(verts, inds, {wp.x, wp.y + 0.35f, wp.z}, prop_idx, true);
            }
        }
        // 3c. Dedicated UrbanPark City Blocks & Monumental Fountain Plaza (driven directly by extracted CityBlock.is_park!)
        if (geo.heightfield && resolved_hcol && !geo.city->buildings.empty()) {
            std::vector<Vec3f> park_centers;
            for (const auto& blk : geo.city->blocks) {
                if (blk.is_park) park_centers.push_back(blk.centroid);
            }
            if (park_centers.empty()) {
                for (const auto& b : geo.city->buildings) {
                    if (b.zone == BuildingZone::Downtown && !b.is_destroyed) {
                        park_centers.push_back(b.local_to_world({b.width_m * 0.85f + 5.5f, 0.0f, 0.0f}));
                        break;
                    }
                }
            }
            const auto& hf = *geo.heightfield;
            uint32_t park_seed = 8000u;
            for (const auto& fp_pos : park_centers) {
                const uint32_t pgx = static_cast<uint32_t>(std::clamp(fp_pos.x / std::max(1e-3f, hf.world_size_x), 0.0f, 1.0f) * static_cast<float>(hf.width - 1u));
                const uint32_t pgy = static_cast<uint32_t>(std::clamp(fp_pos.z / std::max(1e-3f, hf.world_size_z), 0.0f, 1.0f) * static_cast<float>(hf.height - 1u));
                const float py = (*resolved_hcol)[static_cast<std::size_t>(pgy) * hf.width + pgx];
                // Stepped stone plaza slab + retaining base
                append_arch_box(verts, inds, {fp_pos.x, py - 1.5f, fp_pos.z}, 0.0f, 17.5f, 4.2f, 17.5f, {0.58f, 0.56f, 0.53f}, 2.0f, 2.0f);
                // Carved marble outer fountain rim + glowing turquoise basin water (matId = 6) + tiered jet!
                append_arch_box(verts, inds, {fp_pos.x, py + 1.05f, fp_pos.z}, 0.0f, 8.4f, 0.95f, 8.4f, {0.82f, 0.80f, 0.76f}, 2.0f, 2.0f);
                append_arch_box(verts, inds, {fp_pos.x, py + 1.38f, fp_pos.z}, 0.0f, 7.0f, 0.38f, 7.0f, {0.10f, 0.55f, 0.72f}, 6.0f, 6.0f);
                append_arch_box(verts, inds, {fp_pos.x, py + 2.35f, fp_pos.z}, 0.0f, 1.8f, 1.9f, 1.8f, {0.84f, 0.82f, 0.78f}, 2.0f, 2.0f);
                append_arch_box(verts, inds, {fp_pos.x, py + 4.2f, fp_pos.z}, 0.0f, 0.55f, 2.6f, 0.55f, {0.75f, 0.94f, 1.0f}, 9.0f, 9.0f);
                // Sculpted park deciduous trees ringing the fountain plaza
                const float corners[6][2] = {{-7.0f, -7.0f}, {7.0f, -7.0f}, {-7.0f, 7.0f}, {7.0f, 7.0f}, {-13.0f, 0.0f}, {0.0f, -13.0f}};
                for (int ci = 0; ci < 6; ++ci) {
                    append_boulevard_tree(verts, inds, {fp_pos.x + corners[ci][0], py + 0.65f, fp_pos.z + corners[ci][1]}, park_seed++, true);
                }
                // Classic copper-roofed Park Gazebo beside the fountain
                const Vec3f gz{fp_pos.x + 6.2f, py + 0.65f, fp_pos.z};
                for (float col_x : {-1.4f, 1.4f}) {
                    for (float col_z : {-1.4f, 1.4f}) {
                        append_arch_box(verts, inds, {gz.x + col_x, gz.y + 1.5f, gz.z + col_z}, 0.0f, 0.22f, 3.0f, 0.22f, {0.42f, 0.28f, 0.16f}, 5.0f, 5.0f);
                    }
                }
                append_arch_box(verts, inds, {gz.x, gz.y + 3.15f, gz.z}, 0.0f, 3.8f, 0.35f, 3.8f, {0.22f, 0.44f, 0.36f}, 5.0f, 5.0f);
                append_arch_box(verts, inds, {gz.x, gz.y + 3.75f, gz.z}, 0.0f, 2.4f, 0.85f, 2.4f, {0.20f, 0.40f, 0.33f}, 5.0f, 5.0f);
                append_arch_box(verts, inds, {gz.x, gz.y + 2.75f, gz.z}, 0.0f, 0.42f, 0.42f, 0.42f, {1.0f, 0.86f, 0.55f}, 9.0f, 9.0f);
            }
        }

        // 3d. Waterfront Marina Piers & Harbor Lighthouse!
        for (const auto& pier : geo.city->waterfront_piers) {
            const float dx = pier.end.x - pier.start.x, dz = pier.end.z - pier.start.z;
            const float plen = std::max(1.0f, std::sqrt(dx * dx + dz * dz));
            const float yaw = std::atan2(-dx / plen, dz / plen);
            const Vec3f mid{(pier.start.x + pier.end.x) * 0.5f, pier.start.y, (pier.start.z + pier.end.z) * 0.5f};
            // Timber/stone pier deck + wooden pilings into lakebed
            append_arch_box(verts, inds, mid, yaw, pier.width_m, 0.65f, plen, {0.48f, 0.36f, 0.24f}, 5.0f, 5.0f);
            for (int k = 0; k <= 4; ++k) {
                const float t = static_cast<float>(k) / 4.0f;
                const float px = pier.start.x + dx * t, pz = pier.start.z + dz * t;
                append_arch_box(verts, inds, {px, pier.start.y - 3.2f, pz}, yaw, pier.width_m * 0.82f, 6.2f, 0.65f, {0.32f, 0.24f, 0.16f}, 5.0f, 5.0f);
            }
            if (pier.has_lighthouse) {
                append_cyl_prism(verts, inds, {pier.end.x, pier.end.y + 0.3f, pier.end.z}, 2.2f, 11.5f, 10, {0.92f, 0.90f, 0.86f}, 5.0f, 5.0f);
                append_cyl_prism(verts, inds, {pier.end.x, pier.end.y + 5.0f, pier.end.z}, 2.25f, 2.4f, 10, {0.82f, 0.18f, 0.14f}, 5.0f, 5.0f);
                append_arch_box(verts, inds, {pier.end.x, pier.end.y + 12.4f, pier.end.z}, 0.0f, 2.0f, 1.6f, 2.0f, {1.0f, 0.92f, 0.60f}, 9.0f, 9.0f);
                out_bounds.expand({pier.end.x, pier.end.y + 14.5f, pier.end.z});
            }
        }

        // 3e. Peri-Urban Countryside Hedgerows, Red-Barn Farmhouses & Terraced Vineyard Trellises!
        for (const auto& fld : geo.city->agricultural_fields) {
            const std::size_t fn = fld.polygon.size();
            for (std::size_t i = 0; i < fn; ++i) {
                const Vec3f& a = fld.polygon[i];
                const Vec3f& bp = fld.polygon[(i + 1) % fn];
                const float dx = bp.x - a.x, dz = bp.z - a.z;
                const float el = std::sqrt(dx * dx + dz * dz);
                if (el < 2.0f) continue;
                const float yaw = std::atan2(-dx / el, dz / el);
                // Rural bocage hedgerow lining the agricultural parcel border
                append_arch_box(verts, inds, {(a.x + bp.x) * 0.5f, (a.y + bp.y) * 0.5f + 0.75f, (a.z + bp.z) * 0.5f},
                                yaw, 1.35f, 1.65f, el, {0.16f, 0.34f, 0.12f}, 7.0f, 7.0f);
            }
            if ((fld.id % 3u) == 1u) {
                // Classic rural red-timber barn beside the field!
                const Vec3f& bp = fld.polygon.empty() ? fld.centroid : fld.polygon[0];
                append_arch_box(verts, inds, {bp.x, bp.y + 2.4f, bp.z}, fld.row_yaw_rad, 8.2f, 4.8f, 11.5f, {0.64f, 0.20f, 0.14f}, 5.0f, 5.0f);
                append_arch_box(verts, inds, {bp.x, bp.y + 5.6f, bp.z}, fld.row_yaw_rad, 6.2f, 2.0f, 11.8f, {0.26f, 0.27f, 0.30f}, 5.0f, 5.0f);
            }
        }

        // 3f. High-Voltage Steel Lattice Power Transmission Pylons + Sagging Catenary Cables!
        for (std::size_t i = 0; i < geo.city->power_pylons.size(); ++i) {
            const auto& py = geo.city->power_pylons[i];
            const float ph = py.height_m;
            const Vec3f steel{0.46f, 0.49f, 0.53f};
            // Tapered steel pylon legs + twin horizontal cross-arms
            append_arch_box(verts, inds, {py.pos.x, py.pos.y + ph * 0.5f, py.pos.z}, py.yaw_rad, 2.2f, ph, 2.2f, steel, 5.0f, 5.0f);
            append_arch_box(verts, inds, {py.pos.x, py.pos.y + ph * 0.72f, py.pos.z}, py.yaw_rad, 11.5f, 0.65f, 1.1f, steel, 5.0f, 5.0f);
            append_arch_box(verts, inds, {py.pos.x, py.pos.y + ph * 0.90f, py.pos.z}, py.yaw_rad, 8.5f, 0.55f, 0.95f, steel, 5.0f, 5.0f);
            out_bounds.expand({py.pos.x, py.pos.y + ph + 1.0f, py.pos.z});

            if (i + 1 < geo.city->power_pylons.size()) {
                const auto& pnxt = geo.city->power_pylons[i + 1];
                const float c0 = std::cos(py.yaw_rad), s0 = std::sin(py.yaw_rad);
                const float c1 = std::cos(pnxt.yaw_rad), s1 = std::sin(pnxt.yaw_rad);
                for (float arm_x : {-4.8f, 4.8f}) {
                    const Vec3f a{py.pos.x + arm_x * c0, py.pos.y + ph * 0.72f, py.pos.z + arm_x * s0};
                    const Vec3f bp{pnxt.pos.x + arm_x * c1, pnxt.pos.y + pnxt.height_m * 0.72f, pnxt.pos.z + arm_x * s1};
                    const Vec3f mid{(a.x + bp.x) * 0.5f, (a.y + bp.y) * 0.5f - 4.2f, (a.z + bp.z) * 0.5f};
                    append_cable_strut(verts, inds, a, mid, 0.16f, {0.14f, 0.15f, 0.17f});
                    append_cable_strut(verts, inds, mid, bp, 0.16f, {0.14f, 0.15f, 0.17f});
                }
            }
        }

        // 3g. Foaming 3D Cliff Waterfalls & Plunge Pool Mist!
        for (const auto& wf : geo.city->waterfalls) {
            const Vec3f d = wf.bottom_pos - wf.top_pos;
            const float hlen = std::max(1.0f, std::sqrt(d.x * d.x + d.z * d.z));
            const float yaw = std::atan2(-d.x / hlen, d.z / hlen);
            // Cascading translucent turquoise-white water curtain
            append_cable_strut(verts, inds, wf.top_pos, wf.bottom_pos, wf.width_m * 0.35f, {0.72f, 0.92f, 0.99f});
            // Frothy white plunge-pool foam halo at cliff base
            append_arch_box(verts, inds, {wf.bottom_pos.x, wf.bottom_pos.y + 0.6f, wf.bottom_pos.z},
                            yaw, wf.width_m * 1.4f, 1.3f, wf.width_m * 1.1f, {0.86f, 0.96f, 1.0f}, 9.0f, 9.0f);
        }
    }

    // 4. Instanced vegetation, rocks and pieces
    build_scene_instances(geo, scene);

    // 5. Standalone PolyMesh (SDF cave arches, Destruction ruins, Procedural Trees, Cloth Banners, Catenary Wires!)
    // Skip duplicate CGAArchDetails overlay when rich geo.city buildings already drew pitched roofs & chimneys!
    const bool skip_dup_cga = (geo.city && !geo.city->empty() && geo.mesh &&
                               geo.mesh->material_name == "SeedxelCGAArchDetails");
    if (!skip_dup_cga && geo.mesh && geo.mesh->vertex_count() > 0 && geo.mesh->indices && !geo.mesh->indices->empty()) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        const auto& pos = *geo.mesh->positions;
        const bool has_nrm = geo.mesh->normals && geo.mesh->normals->size() == pos.size();
        const bool has_uv = geo.mesh->uvs && geo.mesh->uvs->size() == pos.size();
        const bool has_col = geo.mesh->colors && geo.mesh->colors->size() == pos.size();
        const bool is_ruins = geo.mesh->material_name.find("Ruins") != std::string::npos ||
                              geo.mesh->material_name.find("Fracture") != std::string::npos;
        const bool is_sdf = geo.mesh->material_name.find("Sdf") != std::string::npos;
        const Vec3f default_col = is_ruins ? Vec3f{0.58f, 0.55f, 0.50f}
                                           : (is_sdf ? Vec3f{0.58f, 0.44f, 0.33f} : Vec3f{0.66f, 0.68f, 0.72f});
        for (std::size_t i = 0; i < pos.size(); ++i) {
            const Vec3f n = has_nrm ? (*geo.mesh->normals)[i] : Vec3f{0.0f, 1.0f, 0.0f};
            const Vec2f uv = has_uv ? (*geo.mesh->uvs)[i] : Vec2f{pos[i].x, pos[i].z};
            const Vec3f col = has_col ? (*geo.mesh->colors)[i] : default_col;
            verts.push_back({pos[i].x, pos[i].y, pos[i].z, n.x, n.y, n.z, col.x, col.y, col.z, uv.x, uv.y, 8.0f});
            out_bounds.expand(pos[i]);
        }
        for (std::size_t t = 0; t + 2 < geo.mesh->indices->size(); t += 3) {
            const uint32_t* tri = geo.mesh->indices->data() + t;
            if (tri[0] >= pos.size() || tri[1] >= pos.size() || tri[2] >= pos.size()) continue;
            inds.insert(inds.end(), {base + tri[0], base + tri[1], base + tri[2]});
        }
    }
}

uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v * 0x9E3779B97F4A7C15ull;
    h = (h << 27u) | (h >> 37u);
    return h * 0x94D049BB133111EBull + 0x52DCE729ull;
}

// Hash of every byte, computed in parallel over fixed-size blocks.
uint64_t hash_block(const void* data, std::size_t bytes) {
    constexpr std::size_t kBlock = std::size_t{1} << 20u;
    const auto* src = static_cast<const uint8_t*>(data);
    std::vector<uint64_t> parts((bytes + kBlock - 1u) / kBlock, 0u);
    parallel_for(0, parts.size(), 1, [&](std::size_t first, std::size_t last) {
        for (std::size_t p = first; p < last; ++p) {
            const uint8_t* at = src + p * kBlock;
            std::size_t left = std::min(kBlock, bytes - p * kBlock);
            uint64_t lanes[4] = {0x243F6A8885A308D3ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull};
            for (; left >= 32u; left -= 32u, at += 32u) {
                uint64_t words[4];
                std::memcpy(words, at, sizeof(words));
                for (int k = 0; k < 4; ++k) lanes[k] = mix64(lanes[k], words[k]);
            }
            for (; left > 0u; --left, ++at) lanes[left % 4u] = mix64(lanes[left % 4u], *at);
            parts[p] = mix64(mix64(lanes[0], lanes[1]), mix64(lanes[2], lanes[3]));
        }
    });
    uint64_t h = mix64(0x452821E638D01377ull, bytes);
    for (uint64_t part : parts) h = mix64(h, part);
    return h;
}

template <typename T>
uint64_t hash_vector(uint64_t h, const std::vector<T>& v) {
    return mix64(h, hash_block(v.data(), v.size() * sizeof(T)));
}

uint64_t hash_scene(const SceneMesh& scene) {
    uint64_t h = hash_vector(0x5EEDull, scene.verts);
    h = hash_vector(h, scene.inds);
    h = hash_vector(h, scene.instances);
    for (const auto& proto : scene.prototypes) {
        h = hash_vector(h, proto.verts);
        h = hash_vector(h, proto.inds);
        h = hash_vector(h, proto.lods);
        h = mix64(h, (static_cast<uint64_t>(proto.first_instance) << 32u) | proto.instance_count);
    }
    return h;
}

std::shared_ptr<SceneMesh> build_scene(const GeometryContainer& geo, const graph::EvalContext& ctx,
                                       const SceneBuildOptions& options) {
    auto scene = std::make_shared<SceneMesh>();
    std::optional<float> section_y = section_plane(geo, options.section_height_m);
    build_scene_geometry(geo, ctx, options, section_y, *scene);
    if (options.section_height_m > 0.0f && scene->bounds.valid) {
        if (!section_y) section_y = scene->bounds.min_pt.y + options.section_height_m;
        clip_scene_above(*scene, *section_y);
    }
    scene->content_hash = hash_scene(*scene);
    return scene;
}

// Components of a cooked geometry are immutable, so owning the same objects means having the same content.
// The weak references keep an address from being mistaken for the object that used to live there.
struct SceneKey {
    std::array<std::weak_ptr<const void>, 6> parts;
    std::string season;
    uint32_t terrain_stride = 1;
    float section_height_m = 0.0f;

    SceneKey(const GeometryContainer& geo, const SceneBuildOptions& options)
        : parts{geo.heightfield, geo.curves, geo.city, geo.instances, geo.points, geo.mesh},
          terrain_stride(options.terrain_stride), section_height_m(options.section_height_m) {
        const auto it = geo.metadata.find("biome_season");
        if (it != geo.metadata.end()) season = it->second;
    }

    bool matches(const SceneKey& o) const {
        if (season != o.season || terrain_stride != o.terrain_stride || section_height_m != o.section_height_m) return false;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const auto a = parts[i].lock(), b = o.parts[i].lock();
            if (a != b || parts[i].owner_before(o.parts[i]) || o.parts[i].owner_before(parts[i])) return false;
        }
        return true;
    }
};

struct SceneCache {
    static constexpr std::size_t kEntries = 2;
    std::mutex mutex;
    std::deque<std::pair<SceneKey, std::shared_ptr<const SceneMesh>>> entries; // most recent first
};

SceneCache& scene_cache() {
    static SceneCache cache;
    return cache;
}

} // namespace

std::size_t SceneMesh::byte_size() const {
    std::size_t bytes = verts.size() * sizeof(Vertex3D) + inds.size() * sizeof(uint32_t) +
                        instances.size() * sizeof(InstanceData);
    for (const auto& p : prototypes) bytes += p.verts.size() * sizeof(Vertex3D) + p.inds.size() * sizeof(uint32_t);
    return bytes;
}

std::shared_ptr<const SceneMesh> acquire_scene_mesh(const GeometryContainer& geo, const graph::EvalContext& ctx,
                                                    const SceneBuildOptions& options, bool* cache_hit) {
    SceneBuildOptions opts = options;
    opts.terrain_stride = std::max(1u, opts.terrain_stride);
    opts.section_height_m = std::isfinite(opts.section_height_m) ? std::max(0.0f, opts.section_height_m) : 0.0f;
    SceneKey key(geo, opts);
    SceneCache& cache = scene_cache();
    {
        std::lock_guard lock(cache.mutex);
        for (auto it = cache.entries.begin(); it != cache.entries.end(); ++it) {
            if (!it->first.matches(key)) continue;
            auto entry = std::move(*it);
            cache.entries.erase(it);
            cache.entries.push_front(std::move(entry));
            if (cache_hit) *cache_hit = true;
            return cache.entries.front().second;
        }
    }
    if (cache_hit) *cache_hit = false;
    std::shared_ptr<const SceneMesh> scene = build_scene(geo, ctx, opts);
    std::lock_guard lock(cache.mutex);
    cache.entries.emplace_front(std::move(key), scene);
    while (cache.entries.size() > SceneCache::kEntries) cache.entries.pop_back();
    return scene;
}

void clear_scene_mesh_cache() {
    SceneCache& cache = scene_cache();
    std::lock_guard lock(cache.mutex);
    cache.entries.clear();
}

} // namespace sx::viewport::detail
