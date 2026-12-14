#include "sx/viewport/renderer_3d.hpp"
#include "viewport_internal.hpp"
#include "sx/core/hash.hpp"
#include "sx/gpu/slang_compiler.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>

namespace sx::viewport {

namespace {

using detail::Vertex3D;
using detail::InstanceData;

struct Mat4 {
    float m[16]{}; // Column-major for Vulkan/Slang
};

struct alignas(16) SceneUniforms {
    Mat4 view_proj;
    Mat4 light_view_proj;
    Mat4 inv_view_proj;
    float sun_and_mode[4];
    float cam_and_fog[4];
    float shadow_params[4]; // x=enabled, y=bias, z=texelSize, w=strength
    float env_params[4];    // x=time_of_day (0=Day,1=Sunset,2=Night), y=rain_wetness, z=exposure, w=0
    Mat4 light_view_proj0;  // CSM Cascade 0 (Close City Core)
    Mat4 light_view_proj1;  // CSM Cascade 1 (Mid Metropolis)
};

struct alignas(16) CullUniforms {
    float planes[6][4];
    float cam_pos_and_max[4];
    uint32_t total_instances;
    uint32_t mesh_index_count;
    float bounding_radius;
    uint32_t pad0;
};

struct alignas(16) PostUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t mode;
    uint32_t time_of_day;
    float bloom_thresh;
    float bloom_strength;
    float exposure;
    float rain_wetness;
    float near_plane;
    float far_plane;
    float pad0;
    float pad1;
};

Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 o{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            o.m[col * 4 + row] =
                a.m[0 * 4 + row] * b.m[col * 4 + 0] +
                a.m[1 * 4 + row] * b.m[col * 4 + 1] +
                a.m[2 * 4 + row] * b.m[col * 4 + 2] +
                a.m[3 * 4 + row] * b.m[col * 4 + 3];
        }
    }
    return o;
}

// General 4x4 matrix inverse (Gauss-Jordan on column-major Mat4) for sky ray reconstruction
Mat4 mat4_inverse(const Mat4& in) {
    double a[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) a[r][c] = static_cast<double>(in.m[c * 4 + r]);
        a[r][r + 4] = 1.0;
    }
    for (int i = 0; i < 4; ++i) {
        int pivot = i;
        for (int r = i + 1; r < 4; ++r) {
            if (std::abs(a[r][i]) > std::abs(a[pivot][i])) pivot = r;
        }
        if (std::abs(a[pivot][i]) < 1e-12) return Mat4{};
        if (pivot != i) {
            for (int c = 0; c < 8; ++c) std::swap(a[i][c], a[pivot][c]);
        }
        const double inv = 1.0 / a[i][i];
        for (int c = 0; c < 8; ++c) a[i][c] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == i) continue;
            const double f = a[r][i];
            for (int c = 0; c < 8; ++c) a[r][c] -= f * a[i][c];
        }
    }
    Mat4 out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) out.m[c * 4 + r] = static_cast<float>(a[r][c + 4]);
    }
    return out;
}

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

float dot3(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Mat4 look_at(const Vec3f& eye, const Vec3f& target, const Vec3f& up) {
    const Vec3f f = normalize(target - eye);
    const Vec3f s = normalize(cross3(f, up));
    const Vec3f u = cross3(s, f);

    Mat4 r{};
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -dot3(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -dot3(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  dot3(f, eye);
    r.m[3] = 0.0f; r.m[7] = 0.0f; r.m[11] = 0.0f; r.m[15] = 1.0f;
    return r;
}

Mat4 perspective_vulkan(float fov_deg, float aspect, float zn, float zf) {
    const float rad = fov_deg * 3.14159265f / 180.0f;
    const float f = 1.0f / std::tan(rad * 0.5f);
    Mat4 r{};
    r.m[0] = f / std::max(0.01f, aspect);
    r.m[5] = -f; // Flip Y for Vulkan clip space
    r.m[10] = zf / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = (zf * zn) / (zn - zf);
    return r;
}

Mat4 ortho_vulkan(float l, float r_val, float b, float t, float zn, float zf) {
    Mat4 o{};
    o.m[0]  = 2.0f / (r_val - l);
    o.m[5]  = -2.0f / (t - b);
    o.m[10] = -1.0f / (zf - zn);
    o.m[12] = -(r_val + l) / (r_val - l);
    o.m[13] = (t + b) / (t - b);
    o.m[14] = -zn / (zf - zn);
    o.m[15] = 1.0f;
    return o;
}

void extract_frustum_planes(const Mat4& vp, float out_planes[6][4]) {
    auto row = [&](int r) -> std::array<float, 4> {
        return {vp.m[0 * 4 + r], vp.m[1 * 4 + r], vp.m[2 * 4 + r], vp.m[3 * 4 + r]};
    };
    const auto r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
    float raw[6][4] = {
        {r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]},
        {r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]},
        {r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]},
        {r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]},
        {r2[0],         r2[1],         r2[2],         r2[3]},
        {r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]},
    };
    for (int i = 0; i < 6; ++i) {
        const float len = std::sqrt(raw[i][0] * raw[i][0] + raw[i][1] * raw[i][1] + raw[i][2] * raw[i][2]);
        const float inv = (len > 1e-6f) ? (1.0f / len) : 1.0f;
        for (int k = 0; k < 4; ++k) out_planes[i][k] = raw[i][k] * inv;
    }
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

// Sculpted organic multi-cluster foliage sphere (icosahedron-like faceted dome for lush deciduous trees & rooftop gardens!)
void append_foliage_cluster(std::vector<Vertex3D>& verts,
                            std::vector<uint32_t>& inds,
                            const Vec3f& center,
                            float rx, float ry, float rz,
                            const Vec3f& col,
                            float mat_id = 7.0f) {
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

// Forward declaration for helpers below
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
                     float v_base_offset = 0.0f);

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

void append_pitched_roof(std::vector<Vertex3D>& verts,
                         std::vector<uint32_t>& inds,
                         const BuildingSpec& b,
                         float h,
                         float peak_h,
                         const Vec3f& roof_col,
                         const Vec3f& wall_col) {
    const float hw = b.width_m * 0.5f + 0.45f;
    const float hd = b.depth_m * 0.5f + 0.45f;
    const Vec3f fl = b.local_to_world({-hw, h,  hd});
    const Vec3f fr = b.local_to_world({ hw, h,  hd});
    const Vec3f bl = b.local_to_world({-hw, h, -hd});
    const Vec3f br = b.local_to_world({ hw, h, -hd});
    const Vec3f rl = b.local_to_world({-hw, h + peak_h, 0.0f});
    const Vec3f rr = b.local_to_world({ hw, h + peak_h, 0.0f});

    auto add_tri = [&](const Vec3f& a, const Vec3f& bpt, const Vec3f& c, const Vec3f& col, float mat_id,
                       Vec2f uva, Vec2f uvb, Vec2f uvc) {
        const Vec3f fn = normalize(cross3(bpt - a, c - a));
        const uint32_t base = static_cast<uint32_t>(verts.size());
        verts.push_back({a.x, a.y, a.z, fn.x, fn.y, fn.z, col.x, col.y, col.z, uva.x, uva.y, mat_id});
        verts.push_back({bpt.x, bpt.y, bpt.z, fn.x, fn.y, fn.z, col.x, col.y, col.z, uvb.x, uvb.y, mat_id});
        verts.push_back({c.x, c.y, c.z, fn.x, fn.y, fn.z, col.x, col.y, col.z, uvc.x, uvc.y, mat_id});
        inds.push_back(base); inds.push_back(base + 1); inds.push_back(base + 2);
    };

    // Sloped terracotta/slate roof faces (matId = 5)
    add_tri(fl, fr, rr, roof_col, 5.0f, {0, 0}, {b.width_m, 0}, {b.width_m, hd});
    add_tri(fl, rr, rl, roof_col, 5.0f, {0, 0}, {b.width_m, hd}, {0, hd});
    add_tri(br, bl, rl, roof_col, 5.0f, {0, 0}, {b.width_m, 0}, {b.width_m, hd});
    add_tri(br, rl, rr, roof_col, 5.0f, {0, 0}, {b.width_m, hd}, {0, hd});
    // Gable wall triangles (matId = 3)
    add_tri(bl, fl, rl, wall_col, 3.0f, {0, h}, {b.depth_m, h}, {b.depth_m * 0.5f, h + peak_h});
    add_tri(fr, br, rr, wall_col, 3.0f, {0, h}, {b.depth_m, h}, {b.depth_m * 0.5f, h + peak_h});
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

// 12-Sided Curved Cylindrical Glass Skyscraper (Gherkin / Salesforce Tower silhouette with tapered dome crown!)
void append_cylindrical_tower(std::vector<Vertex3D>& verts,
                              std::vector<uint32_t>& inds,
                              const Vec3f& base_center,
                              float radius,
                              float total_h,
                              const Vec3f& glass_col,
                              float mat_id = 4.0f) {
    constexpr int kSegs = 12;
    auto add_frustum = [&](float y0, float y1, float r0, float r1, const Vec3f& col, float m_id, float v0_off) {
        const float perim = 6.2831853f * std::max(r0, r1);
        for (int i = 0; i < kSegs; ++i) {
            const float a0 = static_cast<float>(i) * 6.2831853f / static_cast<float>(kSegs);
            const float a1 = static_cast<float>(i + 1) * 6.2831853f / static_cast<float>(kSegs);
            const float c0 = std::cos(a0), s0 = std::sin(a0);
            const float c1 = std::cos(a1), s1 = std::sin(a1);
            const Vec3f p00{base_center.x + c0 * r0, y0, base_center.z + s0 * r0};
            const Vec3f p10{base_center.x + c1 * r0, y0, base_center.z + s1 * r0};
            const Vec3f p11{base_center.x + c1 * r1, y1, base_center.z + s1 * r1};
            const Vec3f p01{base_center.x + c0 * r1, y1, base_center.z + s0 * r1};
            const Vec3f n0 = normalize({c0, (r0 - r1) / std::max(0.5f, y1 - y0), s0});
            const Vec3f n1 = normalize({c1, (r0 - r1) / std::max(0.5f, y1 - y0), s1});
            const float u0 = (static_cast<float>(i) / static_cast<float>(kSegs)) * perim;
            const float u1 = (static_cast<float>(i + 1) / static_cast<float>(kSegs)) * perim;
            const uint32_t b = static_cast<uint32_t>(verts.size());
            verts.push_back({p00.x, p00.y, p00.z, n0.x, n0.y, n0.z, col.x, col.y, col.z, u0, v0_off, m_id});
            verts.push_back({p10.x, p10.y, p10.z, n1.x, n1.y, n1.z, col.x, col.y, col.z, u1, v0_off, m_id});
            verts.push_back({p11.x, p11.y, p11.z, n1.x, n1.y, n1.z, col.x, col.y, col.z, u1, v0_off + (y1 - y0), m_id});
            verts.push_back({p01.x, p01.y, p01.z, n0.x, n0.y, n0.z, col.x, col.y, col.z, u0, v0_off + (y1 - y0), m_id});
            inds.push_back(b); inds.push_back(b + 1); inds.push_back(b + 2);
            inds.push_back(b); inds.push_back(b + 2); inds.push_back(b + 3);
        }
    };
    const float y0 = base_center.y;
    const float pod_h = std::min(total_h * 0.18f, 5.8f);
    const float mid_h = total_h * 0.62f;
    // Stone curved podium + main gently-bulging glass shaft + glowing sky-lounge ring + tapered dome crown!
    add_frustum(y0, y0 + pod_h, radius * 1.06f, radius * 1.04f, {0.38f, 0.40f, 0.44f}, 3.0f, 0.0f);
    add_frustum(y0 + pod_h, y0 + pod_h + mid_h * 0.55f, radius, radius * 1.04f, glass_col, mat_id, pod_h);
    add_frustum(y0 + pod_h + mid_h * 0.55f, y0 + pod_h + mid_h, radius * 1.04f, radius * 0.92f, glass_col * 1.05f, mat_id, pod_h + mid_h * 0.55f);
    add_frustum(y0 + pod_h + mid_h, y0 + pod_h + mid_h + 0.65f, radius * 0.94f, radius * 0.94f, {0.95f, 0.80f, 0.42f}, 12.0f, 0.0f);
    add_frustum(y0 + pod_h + mid_h + 0.65f, y0 + total_h - 1.5f, radius * 0.90f, radius * 0.52f, glass_col * 1.12f, mat_id, pod_h + mid_h);
    add_frustum(y0 + total_h - 1.5f, y0 + total_h + 1.2f, radius * 0.52f, 0.35f, {0.26f, 0.30f, 0.36f}, 5.0f, 0.0f);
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
                const float byaw = std::atan2(tan.x / l2, tan.z / l2);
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
            for (std::size_t s = 0; s + 1 < n; ++s) {
                const Vec3f& p0 = edge.samples[s];
                const Vec3f& p1 = edge.samples[s + 1];
                const float dx = p1.x - p0.x, dy = p1.y - p0.y, dz = p1.z - p0.z;
                const float seg_len = std::sqrt(dx * dx + dz * dz);
                if (seg_len < 0.2f) continue;
                const float tx = dx / seg_len, tz = dz / seg_len;
                const float rx = -tz, rz = tx;
                const float mid_x = (p0.x + p1.x) * 0.5f;
                const float mid_y = (p0.y + p1.y) * 0.5f;
                const float mid_z = (p0.z + p1.z) * 0.5f;
                const float yaw = std::atan2(-tx, tz);
                const float pitch_approx = std::clamp(dy / seg_len, -0.25f, 0.25f);
                (void)pitch_approx;

                // Elevated sloped asphalt deck quad (matId = 1)
                const uint32_t vb = static_cast<uint32_t>(verts.size());
                const Vec3f asph{0.15f, 0.16f, 0.18f};
                verts.push_back({p0.x - rx * hw, p0.y + 0.18f, p0.z - rz * hw, 0, 1, 0, asph.x, asph.y, asph.z, 0.0f, static_cast<float>(s), 1.0f});
                verts.push_back({p0.x + rx * hw, p0.y + 0.18f, p0.z + rz * hw, 0, 1, 0, asph.x, asph.y, asph.z, 1.0f, static_cast<float>(s), 1.0f});
                verts.push_back({p1.x - rx * hw, p1.y + 0.18f, p1.z - rz * hw, 0, 1, 0, asph.x, asph.y, asph.z, 0.0f, static_cast<float>(s + 1), 1.0f});
                verts.push_back({p1.x + rx * hw, p1.y + 0.18f, p1.z + rz * hw, 0, 1, 0, asph.x, asph.y, asph.z, 1.0f, static_cast<float>(s + 1), 1.0f});
                inds.push_back(vb); inds.push_back(vb + 2); inds.push_back(vb + 1);
                inds.push_back(vb + 1); inds.push_back(vb + 2); inds.push_back(vb + 3);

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
                const float yaw = std::atan2(tx, tz);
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
    for (const auto& node : net.nodes) {
        int road_deg = 0;
        float max_hw = 0.0f;
        for (const auto& edge : net.edges) {
            if (edge.road_class == RoadClass::River || edge.road_class == RoadClass::Rail || edge.is_elevated || edge.is_tunnel) continue;
            if (edge.start_node == node.id || edge.end_node == node.id) {
                ++road_deg;
                max_hw = std::max(max_hw, edge.width * 0.5f);
            }
        }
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

void build_scene_geometry(const GeometryContainer& geo,
                          const graph::EvalContext& ctx,
                          uint32_t terrain_stride,
                          std::vector<Vertex3D>& verts,
                          std::vector<uint32_t>& inds,
                          std::vector<InstanceData>& gpu_instances,
                          Bounds3f& out_bounds) {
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
            verts.reserve(verts.size() + pos.size());
            for (std::size_t i = 0; i < pos.size(); ++i) {
                const float norm_h = std::clamp((pos[i].y - stats.min_value) * inv_span, 0.0f, 1.0f);
                float wm = 0.0f, sm = 0.0f, fl = 0.0f, um = 0.0f, cm = 0.0f, bm = 0.0f;
                if (water_mask || snow_mask || flow_col || urban_mask || crop_mask || bedrock_mask) {
                    const uint32_t gx = static_cast<uint32_t>(std::clamp(pos[i].x / hf.world_size_x, 0.0f, 1.0f) * static_cast<float>(hf.width - 1u));
                    const uint32_t gy = static_cast<uint32_t>(std::clamp(pos[i].z / hf.world_size_z, 0.0f, 1.0f) * static_cast<float>(hf.height - 1u));
                    const std::size_t gidx = static_cast<std::size_t>(gy) * hf.width + gx;
                    if (water_mask) wm = (*water_mask)[gidx];
                    if (snow_mask) sm = (*snow_mask)[gidx];
                    if (flow_col) fl = (*flow_col)[gidx];
                    if (urban_mask) um = (*urban_mask)[gidx];
                    if (crop_mask) cm = (*crop_mask)[gidx];
                    if (bedrock_mask) bm = (*bedrock_mask)[gidx];
                }
                const Vec3f c = terrain_color(norm_h, stats.max_value, nrm[i].y, wm, sm, fl, um, is_winter, cm, bm, pos[i].x, pos[i].z);
                // Switch dense downtown/commercial block ground to crisp paved stone tile grid (matId = 2)!
                const float t_mat = (um > 0.36f && wm < 0.02f && !is_winter && nrm[i].y > 0.78f) ? 2.0f : 0.0f;
                verts.push_back({pos[i].x, pos[i].y, pos[i].z, nrm[i].x, nrm[i].y, nrm[i].z, c.x, c.y, c.z, pos[i].x, pos[i].z, t_mat});
                out_bounds.expand(pos[i]);
            }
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
        const Vec3f res_pal[4] = {
            {0.84f, 0.69f, 0.54f}, // Warm Tuscan ochre
            {0.88f, 0.83f, 0.74f}, // Classic cream limestone
            {0.76f, 0.48f, 0.40f}, // Baked brick red-terracotta
            {0.73f, 0.77f, 0.71f}, // Soft alpine sage stucco
        };
        const Vec3f comm_pal[4] = {
            {0.82f, 0.75f, 0.64f}, // Haussmann sandstone
            {0.66f, 0.40f, 0.32f}, // Historic urban red brick
            {0.78f, 0.79f, 0.81f}, // Modern architectural concrete
            {0.72f, 0.66f, 0.58f}, // Warm travertine stone
        };
        const Vec3f glass_pal[4] = {
            {0.34f, 0.58f, 0.88f}, // Deep sapphire glass
            {0.28f, 0.66f, 0.68f}, // Emerald-teal curtain wall
            {0.62f, 0.52f, 0.42f}, // Warm bronze-amber corporate glass
            {0.46f, 0.56f, 0.68f}, // Steel-blue modern glass
        };

        // Render every building faithfully from its generated CityLayout zone, civic landmark, CGA rules & shape!
        for (const auto& b : geo.city->buildings) {
            const bool is_landmark = b.is_landmark;
            const float h = static_cast<float>(b.floors) * b.floor_height_m;
            const uint32_t bid = b.id;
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

            // ARCHETYPE 0: EXACT WALL-TO-WALL POLYGONAL HAUSSMANN / COMMERCIAL BUILDING + CGA GRAMMAR + STRAIGHT-SKELETON MANSARD ROOF!
            if (b.shape == BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 3) {
                std::vector<Vec3f> poly = b.footprint_polygon;
                double sa = 0.0;
                for (std::size_t i = 0; i < poly.size(); ++i) {
                    const auto& p0 = poly[i];
                    const auto& p1 = poly[(i + 1) % poly.size()];
                    sa += static_cast<double>(p0.x) * p1.z - static_cast<double>(p1.x) * p0.z;
                }
                if (sa < 0.0) std::reverse(poly.begin(), poly.end());
                const std::size_t pn = poly.size();
                const float y_base = b.center.y - foundation_drop;
                const float y_top = b.center.y + h;

                const Vec3f wall_col = (b.zone == BuildingZone::Historic)
                                     ? ((bid % 2u == 0u) ? Vec3f{0.89f, 0.85f, 0.76f} : Vec3f{0.84f, 0.79f, 0.70f})
                                     : comm_pal[bid % 4u];
                const Vec3f roof_col = (b.zone == BuildingZone::Historic) ? Vec3f{0.19f, 0.23f, 0.30f} : Vec3f{0.26f, 0.27f, 0.30f};
                const Vec3f corn_col{0.76f, 0.73f, 0.67f};

                auto push_poly_quad = [&](const Vec3f& a, const Vec3f& bp, const Vec3f& c, const Vec3f& d,
                                          const Vec3f& nn, const Vec3f& col, float u1, float v1, float mat) {
                    const uint32_t vb = static_cast<uint32_t>(verts.size());
                    verts.push_back({a.x, a.y, a.z, nn.x, nn.y, nn.z, col.x, col.y, col.z, 0.0f, 0.0f, mat});
                    verts.push_back({bp.x, bp.y, bp.z, nn.x, nn.y, nn.z, col.x, col.y, col.z, u1, 0.0f, mat});
                    verts.push_back({c.x, c.y, c.z, nn.x, nn.y, nn.z, col.x, col.y, col.z, u1, v1, mat});
                    verts.push_back({d.x, d.y, d.z, nn.x, nn.y, nn.z, col.x, col.y, col.z, 0.0f, v1, mat});
                    inds.push_back(vb); inds.push_back(vb + 1); inds.push_back(vb + 2);
                    inds.push_back(vb); inds.push_back(vb + 2); inds.push_back(vb + 3);
                };

                // 1. Exact beveled wall-to-wall limestone masonry facades (matId = 3 with world-space window UVs!)
                for (std::size_t i = 0; i < pn; ++i) {
                    const Vec3f& p0 = poly[i];
                    const Vec3f& p1 = poly[(i + 1) % pn];
                    const float ex = p1.x - p0.x, ez = p1.z - p0.z;
                    const float el = std::max(1e-4f, std::sqrt(ex * ex + ez * ez));
                    const Vec3f out_n{ez / el, 0.0f, -ex / el};
                    // Ground retaining plinth
                    push_poly_quad({p0.x, y_base, p0.z}, {p1.x, y_base, p1.z}, {p1.x, b.center.y + 0.4f, p1.z}, {p0.x, b.center.y + 0.4f, p0.z},
                                   out_n, {0.50f, 0.49f, 0.47f}, el, foundation_drop, 2.0f);
                    // Main windowed Haussmann facade
                    push_poly_quad({p0.x, b.center.y + 0.4f, p0.z}, {p1.x, b.center.y + 0.4f, p1.z}, {p1.x, y_top, p1.z}, {p0.x, y_top, p0.z},
                                   out_n, wall_col, el, h, 3.0f);
                    // Projecting top stone cornice ledge along street edge
                    const float co = 0.42f;
                    push_poly_quad({p0.x + out_n.x * co, y_top - 0.35f, p0.z + out_n.z * co},
                                   {p1.x + out_n.x * co, y_top - 0.35f, p1.z + out_n.z * co},
                                   {p1.x + out_n.x * co, y_top + 0.25f, p1.z + out_n.z * co},
                                   {p0.x + out_n.x * co, y_top + 0.25f, p0.z + out_n.z * co},
                                   out_n, corn_col, el, 0.6f, 5.0f);
                }

                // 2. Straight-skeleton inward-mitered sloped Parisian Mansard/Hip Roof!
                const float inset_d = std::clamp(std::min(b.width_m, b.depth_m) * 0.22f, 1.4f, 2.8f);
                const float roof_h = (b.zone == BuildingZone::Historic) ? 3.2f : 2.4f;
                Vec3f cen{0.0f, y_top + roof_h, 0.0f};
                for (const auto& pv : poly) { cen.x += pv.x; cen.z += pv.z; }
                cen.x /= static_cast<float>(pn); cen.z /= static_cast<float>(pn);

                std::vector<Vec3f> top_poly(pn);
                for (std::size_t i = 0; i < pn; ++i) {
                    const float dx = cen.x - poly[i].x, dz = cen.z - poly[i].z;
                    const float dl = std::max(1e-4f, std::sqrt(dx * dx + dz * dz));
                    const float k = std::min(0.45f, inset_d / dl);
                    top_poly[i] = {poly[i].x + dx * k, y_top + roof_h, poly[i].z + dz * k};
                }
                for (std::size_t i = 0; i < pn; ++i) {
                    const Vec3f a{poly[i].x, y_top + 0.2f, poly[i].z};
                    const Vec3f bp{poly[(i + 1) % pn].x, y_top + 0.2f, poly[(i + 1) % pn].z};
                    const Vec3f c = top_poly[(i + 1) % pn];
                    const Vec3f d = top_poly[i];
                    const Vec3f u{bp.x - a.x, bp.y - a.y, bp.z - a.z};
                    const Vec3f v{d.x - a.x, d.y - a.y, d.z - a.z};
                    Vec3f nn{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
                    const float nl = std::max(1e-5f, std::sqrt(nn.x * nn.x + nn.y * nn.y + nn.z * nn.z));
                    nn = {nn.x / nl, nn.y / nl, nn.z / nl};
                    if (nn.y < 0.0f) nn = {-nn.x, -nn.y, -nn.z};
                    push_poly_quad(a, bp, c, d, nn, roof_col, 1.0f, 1.0f, 5.0f);
                }
                // Zinc ridge top cap + Parisian stone chimneys
                const uint32_t c_idx = static_cast<uint32_t>(verts.size());
                verts.push_back({cen.x, y_top + roof_h, cen.z, 0, 1, 0, 0.30f, 0.33f, 0.37f, 0.5f, 0.5f, 5.0f});
                for (std::size_t i = 0; i < pn; ++i) {
                    verts.push_back({top_poly[i].x, y_top + roof_h, top_poly[i].z, 0, 1, 0, 0.30f, 0.33f, 0.37f, 0.0f, 0.0f, 5.0f});
                }
                for (std::size_t i = 0; i < pn; ++i) {
                    inds.push_back(c_idx);
                    inds.push_back(c_idx + 1u + static_cast<uint32_t>((i + 1) % pn));
                    inds.push_back(c_idx + 1u + static_cast<uint32_t>(i));
                }
                append_arch_box(verts, inds, {cen.x + 1.2f, y_top + roof_h + 1.1f, cen.z - 0.8f},
                                b.yaw_rad, 0.9f, 2.2f, 1.3f, {0.72f, 0.66f, 0.58f}, 5.0f, 5.0f);

                // CGA Split-Grammar Details: 3D Mansard Dormers, Wrought-Iron Balconies & Cylindrical Haussmann Corner Turret!
                if (b.has_dormers && pn >= 3) {
                    for (std::size_t i = 0; i < pn; ++i) {
                        const Vec3f& p0 = poly[i];
                        const Vec3f& p1 = poly[(i + 1) % pn];
                        const float ex = p1.x - p0.x, ez = p1.z - p0.z;
                        const float el = std::sqrt(ex * ex + ez * ez);
                        if (el < 7.0f) continue;
                        const float dyaw = std::atan2(ez / el, -ex / el);
                        const Vec3f dm{(p0.x + p1.x + top_poly[i].x + top_poly[(i + 1) % pn].x) * 0.25f,
                                       y_top + roof_h * 0.48f,
                                       (p0.z + p1.z + top_poly[i].z + top_poly[(i + 1) % pn].z) * 0.25f};
                        append_arch_box(verts, inds, dm, dyaw, 1.6f, 1.85f, 1.6f, wall_col, 3.0f, 5.0f);
                    }
                }
                if (b.has_balconies && b.floors >= 3 && pn >= 2) {
                    const Vec3f& p0 = poly[0];
                    const Vec3f& p1 = poly[1];
                    const float ex = p1.x - p0.x, ez = p1.z - p0.z;
                    const float el = std::max(1e-4f, std::sqrt(ex * ex + ez * ez));
                    const float ox = ez / el, oz = -ex / el;
                    const float byaw = std::atan2(-ox, oz);
                    const float balc_y = b.center.y + static_cast<float>(b.floors - 1) * b.floor_height_m + 0.25f;
                    append_arch_box(verts, inds, {(p0.x + p1.x) * 0.5f + ox * 0.48f, balc_y, (p0.z + p1.z) * 0.5f + oz * 0.48f},
                                    byaw, el * 0.88f, 0.75f, 0.85f, {0.20f, 0.22f, 0.25f}, 5.0f, 5.0f);
                }
                if (b.has_corner_turret && !poly.empty()) {
                    // Iconic Parisian cylindrical corner turret + conical zinc-slate rotunda dome!
                    const Vec3f& cp = poly[0];
                    const float tr = 2.15f;
                    append_cyl_prism(verts, inds, {cp.x, b.center.y + 2.5f, cp.z}, tr, h - 1.5f, 10, wall_col, 3.0f, 5.0f);
                    append_cyl_prism(verts, inds, {cp.x, y_top + 1.0f, cp.z}, tr * 1.08f, 1.8f, 10, roof_col, 5.0f, 5.0f);
                    append_cyl_prism(verts, inds, {cp.x, y_top + 2.8f, cp.z}, tr * 0.65f, 2.2f, 10, roof_col, 5.0f, 5.0f);
                    append_arch_box(verts, inds, {cp.x, y_top + 5.6f, cp.z}, 0.0f, 0.22f, 2.2f, 0.22f, {0.92f, 0.78f, 0.34f}, 9.0f, 9.0f);
                }
                out_bounds.expand({cen.x, y_top + roof_h + 2.5f, cen.z});
                continue;
            }

            // Architectural paved stone plaza & retaining foundation plinth under every urban building!
            const float plaza_pad = (b.zone == BuildingZone::Downtown || b.zone == BuildingZone::Historic) ? 3.8f
                                  : ((b.zone == BuildingZone::Commercial || b.zone == BuildingZone::Industrial) ? 2.8f : 1.4f);
            append_arch_box(verts, inds,
                            {b.center.x, b.center.y - foundation_drop * 0.5f + 0.35f, b.center.z},
                            b.yaw_rad, b.width_m + plaza_pad, foundation_drop + 0.7f, b.depth_m + plaza_pad,
                            {0.52f, 0.51f, 0.49f}, 2.0f, 2.0f);

            if (is_landmark) {
                // SIGNATURE SUPERTALL LANDMARK TOWER: 3-tier tapering crystalline glass monolith + illuminated crown bands + 20m Spire!
                const float t1 = h * 0.46f, t2 = h * 0.32f, t3 = h * 0.22f;
                const Vec3f crystal_col{0.26f, 0.62f, 0.92f};
                append_arch_box(verts, inds, {b.center.x, b.center.y + t1 * 0.5f, b.center.z}, b.yaw_rad, b.width_m + 1.0f, t1, b.depth_m + 1.0f, crystal_col, 4.0f, 5.0f, 0.0f);
                append_arch_box(verts, inds, {b.center.x, b.center.y + t1 + 0.45f, b.center.z}, b.yaw_rad, b.width_m + 1.3f, 0.75f, b.depth_m + 1.3f, {0.25f, 0.88f, 1.0f}, 12.0f, 12.0f);
                append_arch_box(verts, inds, {b.center.x, b.center.y + t1 + t2 * 0.5f, b.center.z}, b.yaw_rad, b.width_m * 0.78f, t2, b.depth_m * 0.78f, crystal_col * 1.06f, 4.0f, 5.0f, t1);
                append_arch_box(verts, inds, {b.center.x, b.center.y + t1 + t2 + 0.45f, b.center.z}, b.yaw_rad, b.width_m * 0.80f, 0.70f, b.depth_m * 0.80f, {0.25f, 0.88f, 1.0f}, 12.0f, 12.0f);
                append_arch_box(verts, inds, {b.center.x, b.center.y + t1 + t2 + t3 * 0.5f, b.center.z}, b.yaw_rad, b.width_m * 0.54f, t3, b.depth_m * 0.54f, {0.36f, 0.72f, 0.98f}, 4.0f, 5.0f, t1 + t2);
                const float top_y = b.center.y + h;
                append_arch_box(verts, inds, {b.center.x, top_y + 0.6f, b.center.z}, b.yaw_rad, b.width_m * 0.58f, 1.0f, b.depth_m * 0.58f, {1.0f, 0.84f, 0.36f}, 12.0f, 12.0f);
                append_arch_box(verts, inds, {b.center.x, top_y + 10.5f, b.center.z}, b.yaw_rad, 0.55f, 20.0f, 0.55f, {0.82f, 0.86f, 0.92f}, 5.0f, 5.0f);
                append_arch_box(verts, inds, {b.center.x, top_y + 20.8f, b.center.z}, b.yaw_rad, 0.95f, 0.95f, 0.95f, {1.0f, 0.16f, 0.12f}, 12.0f, 12.0f);
                out_bounds.expand({b.center.x, top_y + 21.0f, b.center.z});
                continue;
            }

            if (b.zone == BuildingZone::Downtown) {
                const bool is_curved_cyl = (b.shape == BuildingFootprintShape::Cylindrical);
                const bool is_art_deco = (!is_curved_cyl && (bid % 3u == 0u));
                const float pod_h = std::min(h * 0.22f, 6.4f);
                const float shaft_h = std::max(8.0f, h - pod_h);
                const float setback_h = (b.setback_floors > 0) ? (b.floor_height_m * static_cast<float>(b.setback_floors)) : 0.0f;
                const float main_h = std::max(6.4f, shaft_h - setback_h);

                if (is_curved_cyl) {
                    // ARCHETYPE 6: Curved Cylindrical Glass Skyscraper (Gherkin / Salesforce Tower with dome lantern crown!)
                    const float rad = std::min(b.width_m, b.depth_m) * 0.48f;
                    append_cylindrical_tower(verts, inds, b.center, rad, h + 3.0f, glass_pal[bid % 4u]);
                    out_bounds.expand({b.center.x, b.center.y + h + 5.0f, b.center.z});
                } else if (is_art_deco) {
                    // ARCHETYPE 2: Art-Deco Limestone/Granite Corporate Tower with stepped setbacks & bronze crown!
                    const Vec3f stone_col = (bid % 2u == 0u) ? Vec3f{0.78f, 0.74f, 0.67f} : Vec3f{0.64f, 0.63f, 0.65f};
                    append_arch_box(verts, inds,
                                    {b.center.x, b.center.y + pod_h * 0.5f, b.center.z},
                                    b.yaw_rad, b.width_m + 0.9f, pod_h, b.depth_m + 0.9f,
                                    {0.44f, 0.42f, 0.40f}, 3.0f, 5.0f, 0.0f);
                    append_arch_box(verts, inds,
                                    {b.center.x, b.center.y + pod_h + main_h * 0.5f, b.center.z},
                                    b.yaw_rad, b.width_m, main_h, b.depth_m,
                                    stone_col, 3.0f, 5.0f, pod_h);
                    float top_y = b.center.y + pod_h + main_h;
                    float top_w = b.width_m, top_d = b.depth_m;
                    if (setback_h > 0.5f) {
                        top_w *= 0.72f; top_d *= 0.72f;
                        append_arch_box(verts, inds,
                                        {b.center.x, top_y + setback_h * 0.5f, b.center.z},
                                        b.yaw_rad, top_w, setback_h, top_d,
                                        stone_col, 3.0f, 5.0f, pod_h + main_h);
                        top_y += setback_h;
                    }
                    // Dark bronze crown cornice + mechanical penthouse + beacon spire
                    append_arch_box(verts, inds,
                                    {b.center.x, top_y + 0.5f, b.center.z},
                                    b.yaw_rad, top_w + 0.6f, 1.0f, top_d + 0.6f,
                                    {0.26f, 0.24f, 0.22f}, 5.0f, 5.0f);
                    append_arch_box(verts, inds,
                                    {b.center.x, top_y + 2.4f, b.center.z},
                                    b.yaw_rad, top_w * 0.48f, 3.2f, top_d * 0.48f,
                                    {0.28f, 0.30f, 0.33f}, 5.0f, 5.0f);
                    if (b.floors >= 9) {
                        append_arch_box(verts, inds,
                                        {b.center.x, top_y + 8.5f, b.center.z},
                                        b.yaw_rad, 0.40f, 11.0f, 0.40f,
                                        {0.70f, 0.72f, 0.76f}, 5.0f, 5.0f);
                        append_arch_box(verts, inds,
                                        {b.center.x, top_y + 14.2f, b.center.z},
                                        b.yaw_rad, 0.65f, 0.65f, 0.65f,
                                        {1.0f, 0.85f, 0.55f}, 9.0f, 9.0f);
                    }
                    out_bounds.expand({b.center.x, top_y + 6.0f, b.center.z});
                } else {
                    // ARCHETYPE 1: Sleek Modern Glass Curtain-Wall Skyscraper (L-Shaped Wings, Corner Fins, Terrace Garden & Helipad!)
                    const Vec3f glass_col = glass_pal[bid % 4u];
                    append_arch_box(verts, inds,
                                    {b.center.x, b.center.y + pod_h * 0.5f, b.center.z},
                                    b.yaw_rad, b.width_m + 0.9f, pod_h, b.depth_m + 0.9f,
                                    {0.34f, 0.36f, 0.40f}, 3.0f, 5.0f, 0.0f);
                    // Cantilevered glass lobby entrance canopy + glowing neon retail fascia on street side (+Z)
                    const Vec3f can_p = b.local_to_world({0.0f, 3.3f, b.depth_m * 0.5f + 1.15f});
                    append_arch_box(verts, inds, can_p, b.yaw_rad, b.width_m * 0.58f, 0.30f, 1.85f, {0.22f, 0.25f, 0.30f}, 5.0f, 4.0f);
                    const Vec3f neon_pal[3] = {{0.22f, 0.85f, 1.00f}, {1.00f, 0.68f, 0.20f}, {1.00f, 0.32f, 0.48f}};
                    const Vec3f sign_p = b.local_to_world({0.0f, pod_h - 0.55f, b.depth_m * 0.5f + 0.58f});
                    append_arch_box(verts, inds, sign_p, b.yaw_rad, b.width_m * 0.46f, 0.55f, 0.22f, neon_pal[bid % 3u], 12.0f, 12.0f);

                    // Main glass curtain-wall shaft + 4 dark-steel vertical corner fins
                    append_arch_box(verts, inds,
                                    {b.center.x, b.center.y + pod_h + main_h * 0.5f, b.center.z},
                                    b.yaw_rad, b.width_m, main_h, b.depth_m,
                                    glass_col, 4.0f, 5.0f, pod_h);
                    for (float sx : {-0.5f, 0.5f}) {
                        for (float sz : {-0.5f, 0.5f}) {
                            const Vec3f fin_p = b.local_to_world({sx * b.width_m, pod_h + main_h * 0.5f, sz * b.depth_m});
                            append_arch_box(verts, inds, fin_p, b.yaw_rad, 0.55f, main_h + 0.4f, 0.55f, {0.15f, 0.17f, 0.21f}, 5.0f, 5.0f);
                        }
                    }

                    // Asymmetric L-shaped glass wing on half of downtown towers for rich non-boxy skyline!
                    if (bid % 2u == 1u && b.floors >= 7) {
                        const float wing_h = main_h * 0.64f;
                        const Vec3f wp = b.local_to_world({b.width_m * 0.34f, pod_h + wing_h * 0.5f, -b.depth_m * 0.16f});
                        append_arch_box(verts, inds, wp, b.yaw_rad, b.width_m * 0.52f, wing_h, b.depth_m * 0.68f,
                                        glass_col * 0.92f, 4.0f, 5.0f, pod_h);
                        // Lush green rooftop terrace garden on top of the wing!
                        const Vec3f gp = b.local_to_world({b.width_m * 0.34f, pod_h + wing_h + 0.45f, -b.depth_m * 0.16f});
                        append_foliage_cluster(verts, inds, gp, 1.45f, 0.75f, 1.45f, {0.16f, 0.40f, 0.14f});
                    }

                    // Architectural steel belt collar between main shaft and upper setback
                    float top_y = b.center.y + pod_h + main_h;
                    float top_w = b.width_m, top_d = b.depth_m;
                    if (setback_h > 0.5f) {
                        append_arch_box(verts, inds,
                                        {b.center.x, top_y + 0.35f, b.center.z},
                                        b.yaw_rad, top_w + 0.45f, 0.7f, top_d + 0.45f,
                                        {0.20f, 0.22f, 0.25f}, 5.0f, 5.0f);
                        // Rooftop greenery accents on setback terrace corners (local Y relative to b.center.y!)
                        const Vec3f tg = b.local_to_world({top_w * 0.38f, (top_y - b.center.y) + 1.0f, top_d * 0.38f});
                        append_foliage_cluster(verts, inds, tg, 1.1f, 0.85f, 1.1f, {0.15f, 0.38f, 0.14f});
                        top_w *= 0.76f; top_d *= 0.76f;
                        append_arch_box(verts, inds,
                                        {b.center.x, top_y + setback_h * 0.5f, b.center.z},
                                        b.yaw_rad, top_w, setback_h, top_d,
                                        glass_col, 4.0f, 5.0f, pod_h + main_h);
                        top_y += setback_h;
                    }
                    // Dark charcoal parapet crown + rooftop helipad (tall towers) OR penthouse + spire!
                    append_arch_box(verts, inds,
                                    {b.center.x, top_y + 0.45f, b.center.z},
                                    b.yaw_rad, top_w + 0.35f, 0.9f, top_d + 0.35f,
                                    {0.18f, 0.20f, 0.24f}, 5.0f, 5.0f);
                    if (b.floors >= 11 && top_w >= 8.0f) {
                        // Rooftop Helipad with glowing yellow H marking!
                        append_arch_box(verts, inds, {b.center.x, top_y + 0.96f, b.center.z},
                                        b.yaw_rad, top_w * 0.72f, 0.16f, top_d * 0.72f, {0.26f, 0.28f, 0.31f}, 10.0f, 10.0f);
                        append_arch_box(verts, inds, b.local_to_world({-1.2f, top_y - b.center.y + 1.08f, 0.0f}),
                                        b.yaw_rad, 0.42f, 0.08f, 3.2f, {0.95f, 0.82f, 0.18f}, 12.0f, 12.0f);
                        append_arch_box(verts, inds, b.local_to_world({1.2f, top_y - b.center.y + 1.08f, 0.0f}),
                                        b.yaw_rad, 0.42f, 0.08f, 3.2f, {0.95f, 0.82f, 0.18f}, 12.0f, 12.0f);
                        append_arch_box(verts, inds, b.local_to_world({0.0f, top_y - b.center.y + 1.08f, 0.0f}),
                                        b.yaw_rad, 2.4f, 0.08f, 0.42f, {0.95f, 0.82f, 0.18f}, 12.0f, 12.0f);
                    } else {
                        append_arch_box(verts, inds,
                                        {b.center.x, top_y + 1.8f, b.center.z},
                                        b.yaw_rad, top_w * 0.46f, 2.8f, top_d * 0.46f,
                                        {0.24f, 0.26f, 0.30f}, 5.0f, 5.0f);
                        if (b.floors >= 8) {
                            append_arch_box(verts, inds,
                                            {b.center.x, top_y + 8.0f, b.center.z},
                                            b.yaw_rad, 0.35f, 11.5f, 0.35f,
                                            {0.72f, 0.74f, 0.78f}, 5.0f, 5.0f);
                            append_arch_box(verts, inds,
                                            {b.center.x, top_y + 13.9f, b.center.z},
                                            b.yaw_rad, 0.55f, 0.55f, 0.55f,
                                            {1.0f, 0.16f, 0.12f}, 12.0f, 12.0f);
                        }
                    }
                    out_bounds.expand({b.center.x, top_y + 6.0f, b.center.z});
                }
            } else if (b.zone == BuildingZone::Historic) {
                // ARCHETYPE 7: Historic European / Haussmann Courtyard Block (U-shaped wings + Slate Mansard + Limestone Cornice!)
                const Vec3f wall_col = (bid % 2u == 0u) ? Vec3f{0.85f, 0.79f, 0.68f} : Vec3f{0.80f, 0.72f, 0.60f};
                append_arch_box(verts, inds, {b.center.x, b.center.y + h * 0.5f, b.center.z}, b.yaw_rad, b.width_m, h, b.depth_m, wall_col, 3.0f, 5.0f, 0.0f);
                if (b.shape == BuildingFootprintShape::UShapeCourtyard) {
                    const Vec3f wl = b.local_to_world({-b.width_m * 0.34f, h * 0.46f, -b.depth_m * 0.42f});
                    const Vec3f wr = b.local_to_world({ b.width_m * 0.34f, h * 0.46f, -b.depth_m * 0.42f});
                    append_arch_box(verts, inds, wl, b.yaw_rad, b.width_m * 0.32f, h * 0.92f, b.depth_m * 0.45f, wall_col, 3.0f, 5.0f, 0.0f);
                    append_arch_box(verts, inds, wr, b.yaw_rad, b.width_m * 0.32f, h * 0.92f, b.depth_m * 0.45f, wall_col, 3.0f, 5.0f, 0.0f);
                }
                append_arch_box(verts, inds, {b.center.x, b.center.y + h + 0.35f, b.center.z}, b.yaw_rad, b.width_m + 0.95f, 0.72f, b.depth_m + 0.95f, {0.78f, 0.74f, 0.66f}, 2.0f, 2.0f);
                append_arch_box(verts, inds, {b.center.x, b.center.y + h + 1.55f, b.center.z}, b.yaw_rad, b.width_m * 0.94f, 1.9f, b.depth_m * 0.94f, {0.19f, 0.23f, 0.30f}, 5.0f, 5.0f);
                append_arch_box(verts, inds, {b.center.x, b.center.y + h + 2.85f, b.center.z}, b.yaw_rad, b.width_m * 0.78f, 1.1f, b.depth_m * 0.78f, {0.23f, 0.27f, 0.34f}, 5.0f, 5.0f);
                out_bounds.expand({b.center.x, b.center.y + h + 3.5f, b.center.z});
            } else if (b.zone == BuildingZone::Industrial) {
                // ARCHETYPE 8: Industrial Factory / Logistics Warehouse (Sawtooth Roof + Steel Silos + Tall Smokestack!)
                const Vec3f hall_col = (bid % 2u == 0u) ? Vec3f{0.58f, 0.56f, 0.54f} : Vec3f{0.52f, 0.36f, 0.30f};
                append_arch_box(verts, inds, {b.center.x, b.center.y + h * 0.5f, b.center.z}, b.yaw_rad, b.width_m, h, b.depth_m, hall_col, 3.0f, 5.0f, 0.0f);
                // Sawtooth industrial skylight roof ridges
                const int ridges = 3;
                const float rw = b.width_m / static_cast<float>(ridges);
                for (int ri = 0; ri < ridges; ++ri) {
                    const float rx = -b.width_m * 0.5f + (static_cast<float>(ri) + 0.5f) * rw;
                    const Vec3f rp = b.local_to_world({rx, h + 1.0f, 0.0f});
                    append_arch_box(verts, inds, rp, b.yaw_rad, rw * 0.82f, 2.0f, b.depth_m * 0.96f, {0.34f, 0.38f, 0.42f}, 4.0f, 5.0f);
                }
                // Industrial storage silo + red-and-white smokestack
                const Vec3f silo_p = b.local_to_world({b.width_m * 0.38f, h * 0.65f, -b.depth_m * 0.48f});
                append_arch_box(verts, inds, silo_p, b.yaw_rad, 3.2f, h * 1.35f, 3.2f, {0.72f, 0.74f, 0.76f}, 5.0f, 5.0f);
                if (bid % 2u == 0u) {
                    const Vec3f stk_p = b.local_to_world({-b.width_m * 0.38f, h + 6.5f, -b.depth_m * 0.35f});
                    append_arch_box(verts, inds, stk_p, b.yaw_rad, 1.35f, 13.0f, 1.35f, {0.64f, 0.24f, 0.20f}, 5.0f, 5.0f);
                    append_arch_box(verts, inds, {stk_p.x, stk_p.y + 6.9f, stk_p.z}, b.yaw_rad, 0.6f, 0.6f, 0.6f, {1.0f, 0.18f, 0.14f}, 12.0f, 12.0f);
                }
                out_bounds.expand({b.center.x, b.center.y + h + 13.5f, b.center.z});
            } else if (b.zone == BuildingZone::Commercial) {
                const Vec3f wall_col = comm_pal[bid % 4u];
                const bool is_haussmann = (bid % 2u == 0u);
                append_arch_box(verts, inds,
                                {b.center.x, b.center.y + h * 0.5f, b.center.z},
                                b.yaw_rad, b.width_m, h, b.depth_m,
                                wall_col, 3.0f, 5.0f, 0.0f);
                // Colored retail storefront awning along street frontage (+Z)
                const Vec3f awn_pal[3] = {{0.56f, 0.14f, 0.16f}, {0.14f, 0.34f, 0.22f}, {0.16f, 0.24f, 0.46f}};
                const Vec3f awn_p = b.local_to_world({0.0f, 3.05f, b.depth_m * 0.5f + 0.65f});
                append_arch_box(verts, inds, awn_p, b.yaw_rad, b.width_m * 0.80f, 0.36f, 1.25f, awn_pal[bid % 3u], 5.0f, 5.0f);

                if (is_haussmann) {
                    // ARCHETYPE 3: European / Haussmann Boulevard Block with overhanging stone cornice & Slate Mansard Roof!
                    append_arch_box(verts, inds,
                                    {b.center.x, b.center.y + h + 0.35f, b.center.z},
                                    b.yaw_rad, b.width_m + 0.9f, 0.7f, b.depth_m + 0.9f,
                                    {0.74f, 0.70f, 0.64f}, 2.0f, 2.0f);
                    // Stepped dark slate Mansard roof crown
                    append_arch_box(verts, inds,
                                    {b.center.x, b.center.y + h + 1.55f, b.center.z},
                                    b.yaw_rad, b.width_m * 0.94f, 1.9f, b.depth_m * 0.94f,
                                    {0.20f, 0.23f, 0.28f}, 5.0f, 5.0f);
                    append_arch_box(verts, inds,
                                    {b.center.x, b.center.y + h + 2.85f, b.center.z},
                                    b.yaw_rad, b.width_m * 0.78f, 1.1f, b.depth_m * 0.78f,
                                    {0.24f, 0.27f, 0.32f}, 5.0f, 5.0f);
                    out_bounds.expand({b.center.x, b.center.y + h + 3.5f, b.center.z});
                } else {
                    // ARCHETYPE 4: Contemporary Mixed-Use Block with REAL 3D projecting balconies + Water Tower / Solar Panels!
                    for (uint32_t fl = 1; fl < b.floors; ++fl) {
                        const float by = b.center.y + static_cast<float>(fl) * b.floor_height_m + 0.35f;
                        const Vec3f front_b = b.local_to_world({0.0f, by - b.center.y, b.depth_m * 0.5f + 0.55f});
                        append_arch_box(verts, inds, front_b, b.yaw_rad,
                                        b.width_m * 0.76f, 0.85f, 1.15f,
                                        {0.34f, 0.35f, 0.38f}, 2.0f, 2.0f);
                    }
                    append_arch_box(verts, inds,
                                    {b.center.x, b.center.y + h + 0.40f, b.center.z},
                                    b.yaw_rad, b.width_m + 0.55f, 0.8f, b.depth_m + 0.55f,
                                    {0.36f, 0.36f, 0.38f}, 5.0f, 5.0f);
                    if (bid % 3u == 0u) {
                        // Classic wooden cylindrical rooftop water tower on steel stilts!
                        const Vec3f wt_p = b.local_to_world({-b.width_m * 0.22f, h + 1.5f, -b.depth_m * 0.18f});
                        append_arch_box(verts, inds, wt_p, b.yaw_rad, 1.4f, 1.8f, 1.4f, {0.22f, 0.23f, 0.25f}, 5.0f, 5.0f);
                        append_arch_box(verts, inds, {wt_p.x, wt_p.y + 1.9f, wt_p.z}, b.yaw_rad, 2.3f, 2.4f, 2.3f, {0.48f, 0.33f, 0.21f}, 5.0f, 5.0f);
                        append_arch_box(verts, inds, {wt_p.x, wt_p.y + 3.4f, wt_p.z}, b.yaw_rad, 2.6f, 0.65f, 2.6f, {0.26f, 0.27f, 0.30f}, 5.0f, 5.0f);
                    } else {
                        // Sleek rooftop blue-glass solar panel array + HVAC unit
                        append_arch_box(verts, inds,
                                        {b.center.x, b.center.y + h + 1.35f, b.center.z},
                                        b.yaw_rad, b.width_m * 0.30f, 1.4f, b.depth_m * 0.30f,
                                        {0.32f, 0.34f, 0.38f}, 5.0f, 5.0f);
                        const Vec3f sp = b.local_to_world({b.width_m * 0.22f, h + 1.05f, 0.0f});
                        append_arch_box(verts, inds, sp, b.yaw_rad, b.width_m * 0.36f, 0.18f, b.depth_m * 0.56f,
                                        {0.10f, 0.22f, 0.48f}, 4.0f, 4.0f);
                    }
                    out_bounds.expand({b.center.x, b.center.y + h + 3.8f, b.center.z});
                }
            } else {
                // ARCHETYPE 5: Residential Townhouse with overhanging Pitched Gable Roof + Chimney + Front Porch!
                const Vec3f wall_col = res_pal[bid % 4u];
                const Vec3f roof_col = (bid % 3u == 0u) ? Vec3f{0.22f, 0.25f, 0.30f}
                                     : ((bid % 3u == 1u) ? Vec3f{0.58f, 0.23f, 0.15f} : Vec3f{0.44f, 0.26f, 0.18f});
                const float peak_h = 2.4f + hash_unit_f32(3030u, bid, 5u) * 1.6f;

                append_arch_box(verts, inds,
                                {b.center.x, b.center.y + h * 0.5f, b.center.z},
                                b.yaw_rad, b.width_m, h, b.depth_m,
                                wall_col, 3.0f, 5.0f, 0.0f);
                append_pitched_roof(verts, inds, b, h, peak_h, roof_col, wall_col);
                // Brick chimney
                const Vec3f cpos = b.local_to_world({b.width_m * 0.28f, h + peak_h * 0.75f, -b.depth_m * 0.18f});
                append_arch_box(verts, inds, cpos, b.yaw_rad, 0.85f, 2.2f, 0.85f, {0.52f, 0.31f, 0.25f}, 5.0f, 5.0f);
                out_bounds.expand({b.center.x, b.center.y + h + peak_h + 1.0f, b.center.z});
            }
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
                    if (b.zone == BuildingZone::Downtown) {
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
                    const Vec3f a{py.pos.x + arm_x * c0, py.pos.y + ph * 0.72f, py.pos.z - arm_x * s0};
                    const Vec3f bp{pnxt.pos.x + arm_x * c1, pnxt.pos.y + pnxt.height_m * 0.72f, pnxt.pos.z - arm_x * s1};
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

    // 4. GPU-Driven Indirect Instanced Forests & Shrubs (rich multi-species pine & autumn-tinted deciduous palette!)
    if (geo.instances && !geo.instances->empty()) {
        const auto& inst = *geo.instances;
        gpu_instances.reserve(inst.count());
        for (std::size_t i = 0; i < inst.count(); ++i) {
            const uint32_t pid = inst.prototype_ids[i];
            if (pid > 2u) continue;
            float s = inst.scales[i];
            const float var = hash_unit_f32(9090u, static_cast<uint32_t>(i), 3u);
            Vec3f col{0.10f, 0.28f, 0.12f}; // Deep alpine pine
            if (pid == 1u) {
                // Mix of lush forest oak & golden-amber autumn trees!
                col = (var > 0.76f) ? Vec3f{0.58f, 0.34f, 0.10f}
                                    : Vec3f{0.16f + 0.08f * var, 0.38f + 0.06f * var, 0.12f};
            } else if (pid == 2u) {
                col = {0.20f, 0.34f, 0.13f};
                s *= 0.32f;
            }
            const float yaw = (i < inst.yaw_radians.size()) ? inst.yaw_radians[i] : 0.0f;
            const Vec3f& p = inst.positions[i];
            gpu_instances.push_back({p.x, p.y, p.z, s, col.x, col.y, col.z, yaw});
            out_bounds.expand({p.x, p.y + 11.0f * s, p.z});
        }
    } else if (geo.points && geo.points->positions && !geo.points->positions->empty()) {
        const auto& pts = *geo.points->positions;
        gpu_instances.reserve(pts.size());
        for (std::size_t i = 0; i < pts.size(); ++i) {
            const float s = (geo.points->pscale && i < geo.points->pscale->size()) ? (*geo.points->pscale)[i] : 1.0f;
            const Vec3f& p = pts[i];
            gpu_instances.push_back({p.x, p.y, p.z, std::clamp(s, 0.3f, 2.5f), 0.14f, 0.34f, 0.14f, static_cast<float>(i % 64) * 0.1f});
            out_bounds.expand(p);
        }
    }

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
        for (uint32_t id : *geo.mesh->indices) inds.push_back(base + id);
    }
}

} // namespace

Vec3f Camera3D::eye_position() const {
    const float cp = std::cos(pitch_rad);
    const float sp = std::sin(pitch_rad);
    return {
        target.x + distance * cp * std::sin(yaw_rad),
        target.y + distance * sp,
        target.z + distance * cp * std::cos(yaw_rad),
    };
}

void Camera3D::frame_bounds(const Bounds3f& bounds) {
    if (!bounds.valid) return;
    target = (bounds.min_pt + bounds.max_pt) * 0.5f;
    const Vec3f ext = bounds.max_pt - bounds.min_pt;
    const float diag = std::sqrt(ext.x * ext.x + ext.y * ext.y + ext.z * ext.z);
    distance = std::max(15.0f, diag * 0.62f);
    near_plane = std::max(0.2f, distance * 0.004f);
    far_plane = std::max(1000.0f, distance * 8.0f);
}

bool Vulkan3DRenderer::is_cyveyl_available() {
    return detail::cyveyl_compiled_in();
}

void Vulkan3DRenderer::shutdown_backends() {
    detail::shutdown_cyveyl_runtime();
}

Render3DStats Vulkan3DRenderer::render_scene_rgba8(const GeometryContainer& geo,
                                                   const graph::EvalContext& ctx,
                                                   const Render3DOptions& opts,
                                                   std::vector<uint8_t>& out_rgba8) {
    Render3DStats stats;
    stats.width = opts.width;
    stats.height = opts.height;
    stats.backend_name = "SeedxelNativeVulkan";

    const bool prefer_cyveyl =
        (opts.backend == RenderBackend::Cyveyl) ||
        (opts.backend == RenderBackend::Auto && detail::cyveyl_compiled_in());

    if (!prefer_cyveyl && (!ctx.gpu || !ctx.gpu->is_ready())) {
        stats.error = "Vulkan3DRenderer requires an active VulkanContext";
        return stats;
    }

    std::vector<Vertex3D> verts;
    std::vector<uint32_t> inds;
    std::vector<InstanceData> gpu_instances;
    Bounds3f bounds;
    build_scene_geometry(geo, ctx, opts.terrain_stride, verts, inds, gpu_instances, bounds);
    if ((verts.empty() || inds.empty()) && gpu_instances.empty()) {
        stats.error = "Scene contains no 3D renderable geometry";
        return stats;
    }

    std::vector<Vertex3D> inst_verts;
    std::vector<uint32_t> inst_inds;
    build_tree_prototype_mesh(inst_verts, inst_inds);
    const bool has_static = !verts.empty() && !inds.empty();
    const bool has_instances = !gpu_instances.empty();

    Camera3D cam = opts.camera;
    if (opts.auto_frame) {
        cam.frame_bounds(bounds);
        cam.distance *= std::clamp(opts.distance_scale, 0.08f, 4.0f);
        cam.target.y += opts.target_y_bias;
    }

    // Dispatch to read-only Cyveyl 2.4.0 AAA Vulkan/OpenPBR/PathTracing backend when selected or Auto!
    if (prefer_cyveyl) {
        auto cy_stats = detail::render_scene_cyveyl_rgba8(verts, inds, inst_verts, inst_inds,
                                                          gpu_instances, bounds, cam, opts, out_rgba8);
        // Restore Seedxel VulkanContext's volk dispatch table so both devices coexist cleanly!
        if (ctx.gpu && ctx.gpu->is_ready()) {
            volkLoadInstance(ctx.gpu->instance());
            volkLoadDevice(ctx.gpu->device());
        }
        if (cy_stats.ok || opts.backend == RenderBackend::Cyveyl) {
            return cy_stats;
        }
        // Auto mode: fall back transparently to SeedxelNativeVulkan if Cyveyl failed to initialize
        if (!ctx.gpu || !ctx.gpu->is_ready()) {
            return cy_stats;
        }
    }

    stats.used_camera = cam;
    stats.instances_submitted = gpu_instances.size();
    stats.used_shadows = opts.enable_shadows && (opts.mode == 0);
    stats.used_indirect_instancing = has_instances;

    // Load compiled Slang SPIR-V shaders (sky dome + static + instanced + shadows + compute cull + HDR bloom post)
    const auto shader_dir = std::filesystem::path(gpu::SlangCompiler::default_shader_dir());
    std::vector<uint32_t> sky_vs_spv, sky_fs_spv, vs_spv, vs_inst_spv, fs_spv, sh_vs_spv, sh_inst_vs_spv, cull_cs_spv, post_cs_spv;
    if (!gpu::SlangCompiler::load_spirv_file((shader_dir / "sky_dome.vert.spv").string(), sky_vs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "sky_dome.frag.spv").string(), sky_fs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "viewport_3d.vert.spv").string(), vs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "viewport_3d_instanced.vert.spv").string(), vs_inst_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "viewport_3d.frag.spv").string(), fs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "shadow_depth.vert.spv").string(), sh_vs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "shadow_depth_instanced.vert.spv").string(), sh_inst_vs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "instance_cull.comp.spv").string(), cull_cs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "bloom_post.comp.spv").string(), post_cs_spv, &stats.error)) {
        return stats;
    }

    VkDevice dev = ctx.gpu->device();
    VmaAllocator alloc = ctx.gpu->allocator();
    const uint32_t W = opts.width;
    const uint32_t H = opts.height;
    const uint32_t S = std::clamp(opts.shadow_map_size, 512u, 4096u);

    VkRenderPass main_rp = VK_NULL_HANDLE, shadow_rp = VK_NULL_HANDLE;
    VkImage color_img = VK_NULL_HANDLE, depth_img = VK_NULL_HANDLE, shadow_img = VK_NULL_HANDLE;
    VmaAllocation color_alloc = nullptr, depth_alloc = nullptr, shadow_alloc = nullptr;
    VkImageView color_view = VK_NULL_HANDLE, depth_view = VK_NULL_HANDLE, shadow_view = VK_NULL_HANDLE;
    VkSampler shadow_sampler = VK_NULL_HANDLE, hdr_sampler = VK_NULL_HANDLE;
    VkFramebuffer main_fb = VK_NULL_HANDLE, shadow_fb = VK_NULL_HANDLE;

    VkShaderModule sky_vs_mod = VK_NULL_HANDLE, sky_fs_mod = VK_NULL_HANDLE;
    VkShaderModule vs_mod = VK_NULL_HANDLE, vs_inst_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
    VkShaderModule sh_vs_mod = VK_NULL_HANDLE, sh_inst_vs_mod = VK_NULL_HANDLE, cull_cs_mod = VK_NULL_HANDLE, post_cs_mod = VK_NULL_HANDLE;

    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE, cull_dsl = VK_NULL_HANDLE, post_dsl = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet scene_ds = VK_NULL_HANDLE, cull_ds = VK_NULL_HANDLE, post_ds = VK_NULL_HANDLE;

    VkPipelineLayout scene_pl = VK_NULL_HANDLE, cull_pl = VK_NULL_HANDLE, post_pl = VK_NULL_HANDLE;
    VkPipeline sky_pipe = VK_NULL_HANDLE, main_pipe = VK_NULL_HANDLE, main_inst_pipe = VK_NULL_HANDLE;
    VkPipeline shadow_pipe = VK_NULL_HANDLE, shadow_inst_pipe = VK_NULL_HANDLE;
    VkPipeline cull_pipe = VK_NULL_HANDLE, post_pipe = VK_NULL_HANDLE;

    struct BufRes { VkBuffer buf = VK_NULL_HANDLE; VmaAllocation al = nullptr; void* mapped = nullptr; };
    BufRes vb_static, ib_static, vb_inst_mesh, ib_inst_mesh;
    BufRes ssbo_in_inst, ssbo_vis_inst, ssbo_indirect, ubo_scene, ubo_cull, ubo_post, rb_color;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    auto destroy_buf = [&](BufRes& b) {
        if (b.buf) vmaDestroyBuffer(alloc, b.buf, b.al);
        b = {};
    };

    auto cleanup = [&]() {
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (pool) vkDestroyCommandPool(dev, pool, nullptr);
        destroy_buf(rb_color); destroy_buf(ubo_post); destroy_buf(ubo_cull); destroy_buf(ubo_scene);
        destroy_buf(ssbo_indirect); destroy_buf(ssbo_vis_inst); destroy_buf(ssbo_in_inst);
        destroy_buf(ib_inst_mesh); destroy_buf(vb_inst_mesh);
        destroy_buf(ib_static); destroy_buf(vb_static);
        if (post_pipe) vkDestroyPipeline(dev, post_pipe, nullptr);
        if (cull_pipe) vkDestroyPipeline(dev, cull_pipe, nullptr);
        if (shadow_inst_pipe) vkDestroyPipeline(dev, shadow_inst_pipe, nullptr);
        if (shadow_pipe) vkDestroyPipeline(dev, shadow_pipe, nullptr);
        if (main_inst_pipe) vkDestroyPipeline(dev, main_inst_pipe, nullptr);
        if (main_pipe) vkDestroyPipeline(dev, main_pipe, nullptr);
        if (sky_pipe) vkDestroyPipeline(dev, sky_pipe, nullptr);
        if (post_pl) vkDestroyPipelineLayout(dev, post_pl, nullptr);
        if (cull_pl) vkDestroyPipelineLayout(dev, cull_pl, nullptr);
        if (scene_pl) vkDestroyPipelineLayout(dev, scene_pl, nullptr);
        if (desc_pool) vkDestroyDescriptorPool(dev, desc_pool, nullptr);
        if (post_dsl) vkDestroyDescriptorSetLayout(dev, post_dsl, nullptr);
        if (cull_dsl) vkDestroyDescriptorSetLayout(dev, cull_dsl, nullptr);
        if (scene_dsl) vkDestroyDescriptorSetLayout(dev, scene_dsl, nullptr);
        if (post_cs_mod) vkDestroyShaderModule(dev, post_cs_mod, nullptr);
        if (cull_cs_mod) vkDestroyShaderModule(dev, cull_cs_mod, nullptr);
        if (sh_inst_vs_mod) vkDestroyShaderModule(dev, sh_inst_vs_mod, nullptr);
        if (sh_vs_mod) vkDestroyShaderModule(dev, sh_vs_mod, nullptr);
        if (fs_mod) vkDestroyShaderModule(dev, fs_mod, nullptr);
        if (vs_inst_mod) vkDestroyShaderModule(dev, vs_inst_mod, nullptr);
        if (vs_mod) vkDestroyShaderModule(dev, vs_mod, nullptr);
        if (sky_fs_mod) vkDestroyShaderModule(dev, sky_fs_mod, nullptr);
        if (sky_vs_mod) vkDestroyShaderModule(dev, sky_vs_mod, nullptr);
        if (shadow_fb) vkDestroyFramebuffer(dev, shadow_fb, nullptr);
        if (main_fb) vkDestroyFramebuffer(dev, main_fb, nullptr);
        if (hdr_sampler) vkDestroySampler(dev, hdr_sampler, nullptr);
        if (shadow_sampler) vkDestroySampler(dev, shadow_sampler, nullptr);
        if (shadow_view) vkDestroyImageView(dev, shadow_view, nullptr);
        if (depth_view) vkDestroyImageView(dev, depth_view, nullptr);
        if (color_view) vkDestroyImageView(dev, color_view, nullptr);
        if (shadow_img) vmaDestroyImage(alloc, shadow_img, shadow_alloc);
        if (depth_img) vmaDestroyImage(alloc, depth_img, depth_alloc);
        if (color_img) vmaDestroyImage(alloc, color_img, color_alloc);
        if (shadow_rp) vkDestroyRenderPass(dev, shadow_rp, nullptr);
        if (main_rp) vkDestroyRenderPass(dev, main_rp, nullptr);
    };

    // 1. Render Passes (Main pass writes true linear HDR to RGBA16F -> sampled by GPU Compute Bloom!)
    {
        VkAttachmentDescription satt{0, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                                     VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkAttachmentReference sref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription ssub{}; ssub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; ssub.pDepthStencilAttachment = &sref;
        VkRenderPassCreateInfo srpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &satt, 1, &ssub, 0, nullptr};
        if (vkCreateRenderPass(dev, &srpci, nullptr, &shadow_rp) != VK_SUCCESS) {
            stats.error = "vkCreateRenderPass(shadow) failed"; cleanup(); return stats;
        }

        VkAttachmentDescription atts[2]{};
        atts[0] = {0, VK_FORMAT_R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                   VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        atts[1] = {0, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                   VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription msub{}; msub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        msub.colorAttachmentCount = 1; msub.pColorAttachments = &cref; msub.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo mrpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &msub, 0, nullptr};
        if (vkCreateRenderPass(dev, &mrpci, nullptr, &main_rp) != VK_SUCCESS) {
            stats.error = "vkCreateRenderPass(main) failed"; cleanup(); return stats;
        }
    }

    // 2. HDR Color, Depth & Shadow Map Images
    auto make_img = [&](uint32_t iw, uint32_t ih, VkFormat fmt, VkImageUsageFlags usage, VkImage& img, VmaAllocation& al) -> bool {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D; ici.format = fmt; ici.extent = {iw, ih, 1};
        ici.mipLevels = 1; ici.arrayLayers = 1; ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL; ici.usage = usage;
        VmaAllocationCreateInfo aci{}; aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        return vmaCreateImage(alloc, &ici, &aci, &img, &al, nullptr) == VK_SUCCESS;
    };

    if (!make_img(W, H, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, color_img, color_alloc) ||
        !make_img(W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, depth_img, depth_alloc) ||
        !make_img(S, S, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, shadow_img, shadow_alloc)) {
        stats.error = "Failed to allocate 3D HDR render target / shadow images"; cleanup(); return stats;
    }

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.image = color_img; ivci.format = VK_FORMAT_R16G16B16A16_SFLOAT; ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCreateImageView(dev, &ivci, nullptr, &color_view);
    ivci.image = depth_img; ivci.format = VK_FORMAT_D32_SFLOAT; ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCreateImageView(dev, &ivci, nullptr, &depth_view);
    ivci.image = shadow_img; ivci.format = VK_FORMAT_D32_SFLOAT; ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCreateImageView(dev, &ivci, nullptr, &shadow_view);

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    vkCreateSampler(dev, &sci, nullptr, &shadow_sampler);

    VkSamplerCreateInfo hsci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    hsci.magFilter = VK_FILTER_LINEAR; hsci.minFilter = VK_FILTER_LINEAR;
    hsci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    hsci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    vkCreateSampler(dev, &hsci, nullptr, &hdr_sampler);

    VkImageView mviews[2] = {color_view, depth_view};
    VkFramebufferCreateInfo mfbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, main_rp, 2, mviews, W, H, 1};
    vkCreateFramebuffer(dev, &mfbci, nullptr, &main_fb);
    VkFramebufferCreateInfo sfbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, shadow_rp, 1, &shadow_view, S, S, 1};
    vkCreateFramebuffer(dev, &sfbci, nullptr, &shadow_fb);

    // 3. Descriptor Set Layouts, Pool & Pipelines
    VkDescriptorSetLayoutBinding scene_binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sdslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, scene_binds};
    vkCreateDescriptorSetLayout(dev, &sdslci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding cull_binds[4] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo cdslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, cull_binds};
    vkCreateDescriptorSetLayout(dev, &cdslci, nullptr, &cull_dsl);

    VkDescriptorSetLayoutBinding post_binds[4] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo pdslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, post_binds};
    vkCreateDescriptorSetLayout(dev, &pdslci, nullptr, &post_dsl);

    VkDescriptorPoolSize psizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 6},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 6, 3, psizes};
    vkCreateDescriptorPool(dev, &dpci, nullptr, &desc_pool);

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool, 1, &scene_dsl};
    vkAllocateDescriptorSets(dev, &dsai, &scene_ds);
    dsai.pSetLayouts = &cull_dsl;
    vkAllocateDescriptorSets(dev, &dsai, &cull_ds);
    dsai.pSetLayouts = &post_dsl;
    vkAllocateDescriptorSets(dev, &dsai, &post_ds);

    VkPushConstantRange shadow_pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_dsl, 1, &shadow_pcr};
    vkCreatePipelineLayout(dev, &plci, nullptr, &scene_pl);
    plci.pushConstantRangeCount = 0;
    plci.pPushConstantRanges = nullptr;
    plci.pSetLayouts = &cull_dsl;
    vkCreatePipelineLayout(dev, &plci, nullptr, &cull_pl);
    plci.pSetLayouts = &post_dsl;
    vkCreatePipelineLayout(dev, &plci, nullptr, &post_pl);

    auto make_sm = [&](const std::vector<uint32_t>& code, VkShaderModule& mod) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4, code.data()};
        vkCreateShaderModule(dev, &ci, nullptr, &mod);
    };
    make_sm(sky_vs_spv, sky_vs_mod);
    make_sm(sky_fs_spv, sky_fs_mod);
    make_sm(vs_spv, vs_mod);
    make_sm(vs_inst_spv, vs_inst_mod);
    make_sm(fs_spv, fs_mod);
    make_sm(sh_vs_spv, sh_vs_mod);
    make_sm(sh_inst_vs_spv, sh_inst_vs_mod);
    make_sm(cull_cs_spv, cull_cs_mod);
    make_sm(post_cs_spv, post_cs_mod);

    // Compute culling & HDR Bloom post-process pipelines
    {
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cull_cs_mod, "computeMain", nullptr};
        cpci.layout = cull_pl;
        if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &cull_pipe) != VK_SUCCESS) {
            stats.error = "vkCreateComputePipelines(cull) failed"; cleanup(); return stats;
        }
        cpci.stage.module = post_cs_mod;
        cpci.layout = post_pl;
        if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &post_pipe) != VK_SUCCESS) {
            stats.error = "vkCreateComputePipelines(post) failed"; cleanup(); return stats;
        }
    }

    // Graphics pipelines helper (supports vertexless sky dome, depth-only shadow, and 4-attribute PBR scene)
    auto make_gfx_pipe = [&](VkShaderModule vm, const char* ventry, VkShaderModule fm, VkRenderPass rp,
                             uint32_t vp_w, uint32_t vp_h, bool depth_only, bool is_sky, VkPipeline& out_p) -> bool {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, ventry, nullptr};
        uint32_t stage_cnt = 1;
        if (!depth_only) {
            stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "fragmentMain", nullptr};
            stage_cnt = 2;
        }
        VkVertexInputBindingDescription vbind{0, sizeof(Vertex3D), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattrs[4] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
            {2, 0, VK_FORMAT_R32G32B32_SFLOAT, 24},
            {3, 0, VK_FORMAT_R32G32B32_SFLOAT, 36},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0,
                                                is_sky ? 0u : 1u, is_sky ? nullptr : &vbind,
                                                is_sky ? 0u : 4u, is_sky ? nullptr : vattrs};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkViewport vp{0.0f, 0.0f, static_cast<float>(vp_w), static_cast<float>(vp_h), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {vp_w, vp_h}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable = depth_only ? VK_TRUE : VK_FALSE;
        rs.depthBiasConstantFactor = depth_only ? 1.4f : 0.0f;
        rs.depthBiasSlopeFactor = depth_only ? 1.65f : 0.0f;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 0, nullptr, VK_FALSE, VK_FALSE};
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = is_sky ? VK_FALSE : VK_TRUE;
        ds.depthWriteEnable = is_sky ? VK_FALSE : VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, depth_only ? 0u : 1u, depth_only ? nullptr : &cba, {0, 0, 0, 0}};

        VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn_ci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = stage_cnt; gpci.pStages = stages;
        gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vps; gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms; gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb; gpci.layout = scene_pl; gpci.renderPass = rp;
        gpci.pDynamicState = depth_only ? &dyn_ci : nullptr;
        return vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &out_p) == VK_SUCCESS;
    };

    if (!make_gfx_pipe(sky_vs_mod, "vertexMain", sky_fs_mod, main_rp, W, H, false, true, sky_pipe) ||
        !make_gfx_pipe(vs_mod, "vertexMain", fs_mod, main_rp, W, H, false, false, main_pipe) ||
        !make_gfx_pipe(vs_inst_mod, "vertexInstancedMain", fs_mod, main_rp, W, H, false, false, main_inst_pipe) ||
        !make_gfx_pipe(sh_vs_mod, "vertexMain", VK_NULL_HANDLE, shadow_rp, S, S, true, false, shadow_pipe) ||
        !make_gfx_pipe(sh_inst_vs_mod, "vertexInstancedMain", VK_NULL_HANDLE, shadow_rp, S, S, true, false, shadow_inst_pipe)) {
        stats.error = "vkCreateGraphicsPipelines failed"; cleanup(); return stats;
    }

    // 4. Allocate & Upload Buffers
    auto make_buf = [&](std::size_t bytes, VkBufferUsageFlags usage, bool host_read, BufRes& out) -> bool {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = std::max<std::size_t>(bytes, 64u);
        bci.usage = usage;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = (host_read ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) |
                    VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo info{};
        if (vmaCreateBuffer(alloc, &bci, &aci, &out.buf, &out.al, &info) != VK_SUCCESS) return false;
        out.mapped = info.pMappedData;
        return true;
    };

    const std::size_t inst_cap = std::max<std::size_t>(1u, gpu_instances.size());
    const std::size_t rb_bytes = static_cast<std::size_t>(W) * H * 4u;

    if (!make_buf(verts.size() * sizeof(Vertex3D), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, false, vb_static) ||
        !make_buf(inds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, false, ib_static) ||
        !make_buf(inst_verts.size() * sizeof(Vertex3D), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, false, vb_inst_mesh) ||
        !make_buf(inst_inds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, false, ib_inst_mesh) ||
        !make_buf(inst_cap * sizeof(InstanceData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, ssbo_in_inst) ||
        !make_buf(inst_cap * sizeof(InstanceData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, ssbo_vis_inst) ||
        !make_buf(sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, true, ssbo_indirect) ||
        !make_buf(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false, ubo_scene) ||
        !make_buf(sizeof(CullUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false, ubo_cull) ||
        !make_buf(sizeof(PostUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false, ubo_post) ||
        !make_buf(rb_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, rb_color)) {
        stats.error = "Failed to allocate 3D Vulkan buffers"; cleanup(); return stats;
    }

    if (has_static) {
        std::memcpy(vb_static.mapped, verts.data(), verts.size() * sizeof(Vertex3D));
        std::memcpy(ib_static.mapped, inds.data(), inds.size() * sizeof(uint32_t));
    }
    std::memcpy(vb_inst_mesh.mapped, inst_verts.data(), inst_verts.size() * sizeof(Vertex3D));
    std::memcpy(ib_inst_mesh.mapped, inst_inds.data(), inst_inds.size() * sizeof(uint32_t));
    if (has_instances) {
        std::memcpy(ssbo_in_inst.mapped, gpu_instances.data(), gpu_instances.size() * sizeof(InstanceData));
    }

    VkDrawIndexedIndirectCommand init_cmd{};
    init_cmd.indexCount = static_cast<uint32_t>(inst_inds.size());
    init_cmd.instanceCount = 0;
    std::memcpy(ssbo_indirect.mapped, &init_cmd, sizeof(init_cmd));

    // Dynamic directional sunlight / moonlight matching Time-of-Day (0=Day, 1=Golden Sunset, 2=Starry Night)
    const Vec3f eye = cam.eye_position();
    const Vec3f sun_dir = (opts.time_of_day == 1u) ? normalize({0.88f, 0.18f, 0.44f})
                        : ((opts.time_of_day == 2u) ? normalize({-0.55f, 0.52f, -0.65f})
                                                    : normalize({0.68f, 0.38f, 0.56f}));
    const Mat4 view = look_at(eye, cam.target, {0.0f, 1.0f, 0.0f});
    const Mat4 proj = perspective_vulkan(cam.fov_deg, static_cast<float>(W) / static_cast<float>(H), cam.near_plane, cam.far_plane);
    const Mat4 view_proj = mat4_mul(proj, view);

    const Vec3f bcenter = bounds.valid ? (bounds.min_pt + bounds.max_pt) * 0.5f : cam.target;
    const Vec3f bext = bounds.valid ? (bounds.max_pt - bounds.min_pt) : Vec3f{200.0f, 100.0f, 200.0f};
    const float bradius = std::max(25.0f, std::sqrt(bext.x * bext.x + bext.y * bext.y + bext.z * bext.z) * 0.56f);
    auto make_light_vp = [&](const Vec3f& center, float rad) -> Mat4 {
        const Vec3f leye = center + sun_dir * (bradius * 2.2f);
        const Mat4 lv = look_at(leye, center, {0.0f, 1.0f, 0.0f});
        const Mat4 lp = ortho_vulkan(-rad, rad, -rad, rad, 1.0f, bradius * 4.8f);
        return mat4_mul(lp, lv);
    };
    const Mat4 light_vp0 = make_light_vp(cam.target, std::max(32.0f, bradius * 0.26f));
    const Mat4 light_vp1 = make_light_vp(cam.target, std::max(70.0f, bradius * 0.58f));
    const Mat4 light_vp  = make_light_vp(bcenter, bradius * 1.02f);

    SceneUniforms sc_u{};
    sc_u.view_proj = view_proj;
    sc_u.light_view_proj = light_vp;
    sc_u.light_view_proj0 = light_vp0;
    sc_u.light_view_proj1 = light_vp1;
    sc_u.inv_view_proj = mat4_inverse(view_proj);
    sc_u.sun_and_mode[0] = sun_dir.x; sc_u.sun_and_mode[1] = sun_dir.y; sc_u.sun_and_mode[2] = sun_dir.z;
    sc_u.sun_and_mode[3] = static_cast<float>(opts.mode);
    sc_u.cam_and_fog[0] = eye.x; sc_u.cam_and_fog[1] = eye.y; sc_u.cam_and_fog[2] = eye.z;
    sc_u.cam_and_fog[3] = std::max(140.0f, cam.distance * 2.5f);
    sc_u.shadow_params[0] = stats.used_shadows ? 1.0f : 0.0f;
    sc_u.shadow_params[1] = 0.0020f;
    sc_u.shadow_params[2] = 1.0f / static_cast<float>(S);
    sc_u.shadow_params[3] = (opts.time_of_day == 2u) ? 0.45f : 0.68f;
    sc_u.env_params[0] = static_cast<float>(std::min(opts.time_of_day, 2u));
    sc_u.env_params[1] = std::clamp(opts.rain_wetness, 0.0f, 1.0f);
    sc_u.env_params[2] = 1.0f;
    sc_u.env_params[3] = 0.0f;
    std::memcpy(ubo_scene.mapped, &sc_u, sizeof(sc_u));

    CullUniforms cu{};
    extract_frustum_planes(view_proj, cu.planes);
    cu.cam_pos_and_max[0] = eye.x; cu.cam_pos_and_max[1] = eye.y; cu.cam_pos_and_max[2] = eye.z;
    cu.cam_pos_and_max[3] = std::max(500.0f, cam.far_plane * 0.9f);
    cu.total_instances = static_cast<uint32_t>(gpu_instances.size());
    cu.mesh_index_count = static_cast<uint32_t>(inst_inds.size());
    cu.bounding_radius = 13.0f;
    std::memcpy(ubo_cull.mapped, &cu, sizeof(cu));

    PostUniforms pu{};
    pu.width = W;
    pu.height = H;
    pu.mode = opts.mode;
    pu.time_of_day = std::min(opts.time_of_day, 2u);
    pu.bloom_thresh = (opts.time_of_day == 2u) ? 0.85f : ((opts.time_of_day == 1u) ? 1.05f : 1.25f);
    pu.bloom_strength = (opts.time_of_day == 2u) ? 0.72f : ((opts.time_of_day == 1u) ? 0.42f : 0.26f);
    pu.exposure = (opts.time_of_day == 2u) ? 1.12f : ((opts.time_of_day == 1u) ? 1.05f : 1.00f);
    pu.rain_wetness = std::clamp(opts.rain_wetness, 0.0f, 1.0f);
    pu.near_plane = cam.near_plane;
    pu.far_plane = cam.far_plane;
    std::memcpy(ubo_post.mapped, &pu, sizeof(pu));

    // Update Descriptor Sets
    VkDescriptorImageInfo dimg{shadow_sampler, shadow_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo dhdr{hdr_sampler, color_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ddep{shadow_sampler, depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo db_vis{ssbo_vis_inst.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo db_sc{ubo_scene.buf, 0, sizeof(SceneUniforms)};
    VkDescriptorBufferInfo db_in{ssbo_in_inst.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo db_ind{ssbo_indirect.buf, 0, sizeof(VkDrawIndexedIndirectCommand)};
    VkDescriptorBufferInfo db_cu{ubo_cull.buf, 0, sizeof(CullUniforms)};
    VkDescriptorBufferInfo db_out{rb_color.buf, 0, rb_bytes};
    VkDescriptorBufferInfo db_pu{ubo_post.buf, 0, sizeof(PostUniforms)};

    VkWriteDescriptorSet writes[11]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dimg, nullptr, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_vis, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &db_sc, nullptr};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cull_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_in, nullptr};
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cull_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_vis, nullptr};
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cull_ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_ind, nullptr};
    writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cull_ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &db_cu, nullptr};
    writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, post_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dhdr, nullptr, nullptr};
    writes[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, post_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_out, nullptr};
    writes[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, post_ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &db_pu, nullptr};
    writes[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, post_ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ddep, nullptr, nullptr};
    vkUpdateDescriptorSets(dev, 11, writes, 0, nullptr);

    // 5. Record GPU Compute Cull -> Shadow Pass -> Sky Dome + PBR Scene + Indirect Foliage -> Readback
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.gpu->graphics_queue_family()};
    vkCreateCommandPool(dev, &cpci, nullptr, &pool);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(dev, &cbai, &cmd);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(dev, &fci, nullptr, &fence);

    const auto t0 = std::chrono::steady_clock::now();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd, &bi);

    // Pass A: GPU Compute Frustum Culling
    if (has_instances) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pl, 0, 1, &cull_ds, 0, nullptr);
        const uint32_t groups = (static_cast<uint32_t>(gpu_instances.size()) + 63u) / 64u;
        vkCmdDispatch(cmd, groups, 1, 1);

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Pass B: 3-Cascade CSM Atlas Directional Sun Shadow Map (3 quadrants inside 4096x4096 D32_SFLOAT!)
    {
        VkClearValue sclear{};
        sclear.depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo srpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, shadow_rp, shadow_fb, {{0, 0}, {S, S}}, 1, &sclear};
        vkCmdBeginRenderPass(cmd, &srpbi, VK_SUBPASS_CONTENTS_INLINE);
        if (stats.used_shadows) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0, nullptr);
            const uint32_t half_s = S / 2u;
            const int32_t qx[3] = {0, static_cast<int32_t>(half_s), 0};
            const int32_t qy[3] = {0, 0, static_cast<int32_t>(half_s)};
            VkDeviceSize off = 0;
            for (uint32_t c_idx = 0; c_idx < 3u; ++c_idx) {
                VkViewport cvp{static_cast<float>(qx[c_idx]), static_cast<float>(qy[c_idx]),
                               static_cast<float>(half_s), static_cast<float>(half_s), 0.0f, 1.0f};
                VkRect2D csc{{qx[c_idx], qy[c_idx]}, {half_s, half_s}};
                vkCmdSetViewport(cmd, 0, 1, &cvp);
                vkCmdSetScissor(cmd, 0, 1, &csc);
                vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &c_idx);
                if (has_static) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipe);
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vb_static.buf, &off);
                    vkCmdBindIndexBuffer(cmd, ib_static.buf, 0, VK_INDEX_TYPE_UINT32);
                    vkCmdDrawIndexed(cmd, static_cast<uint32_t>(inds.size()), 1, 0, 0, 0);
                }
                if (has_instances) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_inst_pipe);
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vb_inst_mesh.buf, &off);
                    vkCmdBindIndexBuffer(cmd, ib_inst_mesh.buf, 0, VK_INDEX_TYPE_UINT32);
                    vkCmdDrawIndexedIndirect(cmd, ssbo_indirect.buf, 0, 1, sizeof(VkDrawIndexedIndirectCommand));
                }
            }
        }
        vkCmdEndRenderPass(cmd);

        VkMemoryBarrier smb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 1, &smb, 0, nullptr, 0, nullptr);
    }

    // Pass C: Atmospheric Sky Dome + Full PBR Scene + GPU Indirect Instanced Foliage!
    {
        VkClearValue clears[2]{};
        clears[0].color = {{0.22f, 0.36f, 0.56f, 1.0f}};
        clears[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo mrpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, main_rp, main_fb, {{0, 0}, {W, H}}, 2, clears};
        vkCmdBeginRenderPass(cmd, &mrpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0, nullptr);

        // 1. Physical Rayleigh/Mie Sky Dome (fullscreen triangle)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pipe);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        VkDeviceSize off = 0;
        if (has_static) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, main_pipe);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb_static.buf, &off);
            vkCmdBindIndexBuffer(cmd, ib_static.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, static_cast<uint32_t>(inds.size()), 1, 0, 0, 0);
        }
        if (has_instances) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, main_inst_pipe);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb_inst_mesh.buf, &off);
            vkCmdBindIndexBuffer(cmd, ib_inst_mesh.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexedIndirect(cmd, ssbo_indirect.buf, 0, 1, sizeof(VkDrawIndexedIndirectCommand));
        }
        vkCmdEndRenderPass(cmd);
    }

    // Pass D: GPU Compute Depth SSAO + FXAA 3.11 + Optical HDR Bloom + Rain Streaks + ACES Filmic -> RGBA8!
    {
        VkMemoryBarrier hdr_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &hdr_mb, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_pl, 0, 1, &post_ds, 0, nullptr);
        vkCmdDispatch(cmd, (W + 15u) / 16u, (H + 15u) / 16u, 1u);

        VkMemoryBarrier host_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &host_mb, 0, nullptr, 0, nullptr);
    }

    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    vkQueueSubmit(ctx.gpu->graphics_queue(), 1, &si, fence);
    vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    const auto t1 = std::chrono::steady_clock::now();

    VkDrawIndexedIndirectCommand final_cmd{};
    vmaInvalidateAllocation(alloc, ssbo_indirect.al, 0, sizeof(final_cmd));
    std::memcpy(&final_cmd, ssbo_indirect.mapped, sizeof(final_cmd));
    stats.instances_visible = final_cmd.instanceCount;
    stats.vertices = verts.size() + static_cast<std::size_t>(final_cmd.instanceCount) * inst_verts.size();
    stats.triangles = (inds.size() / 3) + static_cast<std::size_t>(final_cmd.instanceCount) * (inst_inds.size() / 3);

    vmaInvalidateAllocation(alloc, rb_color.al, 0, rb_bytes);
    out_rgba8.resize(rb_bytes);
    std::memcpy(out_rgba8.data(), rb_color.mapped, rb_bytes);

    stats.gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.ok = true;
    cleanup();
    return stats;
}

bool Vulkan3DRenderer::export_scene_glb(const GeometryContainer& geo,
                                        const graph::EvalContext& ctx,
                                        const std::string& glb_path,
                                        uint32_t terrain_stride,
                                        std::size_t* out_vertices,
                                        std::size_t* out_triangles,
                                        std::string* out_error) {
    std::vector<Vertex3D> verts;
    std::vector<uint32_t> inds;
    std::vector<InstanceData> gpu_instances;
    Bounds3f bounds;
    build_scene_geometry(geo, ctx, std::max(1u, terrain_stride), verts, inds, gpu_instances, bounds);
    if (verts.empty() || inds.empty()) {
        if (out_error) *out_error = "Scene contains no exportable 3D geometry";
        return false;
    }

    // Partition scene into 13 named PBR Material Groups with baked linear vertex COLOR_0 for UE5/Blender/MeshShade!
    struct MatPreset { const char* name; float metallic; float roughness; float em[3]; };
    static const MatPreset kPresets[13] = {
        {"Terrain",             0.00f, 0.88f, {0, 0, 0}},
        {"AsphaltRoad",         0.00f, 0.72f, {0, 0, 0}},
        {"ConcretePlaza",       0.00f, 0.84f, {0, 0, 0}},
        {"MasonryFacade",       0.00f, 0.76f, {0, 0, 0}},
        {"GlassSkyscraper",     0.25f, 0.12f, {0, 0, 0}},
        {"ArchitecturalRoof",   0.15f, 0.72f, {0, 0, 0}},
        {"ReflectiveWater",     0.05f, 0.08f, {0, 0, 0}},
        {"Foliage",             0.00f, 0.84f, {0, 0, 0}},
        {"SdfCliffRock",        0.00f, 0.88f, {0, 0, 0}},
        {"EmissiveStreetlamps", 0.00f, 0.20f, {1.0f, 0.82f, 0.48f}},
        {"IntersectionAsphalt", 0.00f, 0.70f, {0, 0, 0}},
        {"VehicleClearcoat",    0.55f, 0.22f, {0, 0, 0}},
        {"NeonSignage",         0.00f, 0.25f, {0.95f, 0.75f, 0.45f}},
    };

    std::vector<io::GlbMaterialGroup> groups(13);
    for (int m = 0; m < 13; ++m) {
        groups[m].name = kPresets[m].name;
        groups[m].metallic = kPresets[m].metallic;
        groups[m].roughness = kPresets[m].roughness;
        groups[m].emissive[0] = kPresets[m].em[0];
        groups[m].emissive[1] = kPresets[m].em[1];
        groups[m].emissive[2] = kPresets[m].em[2];
    }
    // Embed real tileable procedural PBR Albedo + Tangent-Space Normal PNG textures inside the .glb for UE5 / Blender / MeshShade!
    io::synthesize_procedural_pbr_pngs("asphalt",  128u, groups[1].albedo_png, groups[1].normal_png);
    io::synthesize_procedural_pbr_pngs("concrete", 128u, groups[2].albedo_png, groups[2].normal_png);
    io::synthesize_procedural_pbr_pngs("masonry",  128u, groups[3].albedo_png, groups[3].normal_png);
    io::synthesize_procedural_pbr_pngs("glass",    128u, groups[4].albedo_png, groups[4].normal_png);
    io::synthesize_procedural_pbr_pngs("roof",     128u, groups[5].albedo_png, groups[5].normal_png);

    std::vector<std::vector<uint32_t>> remap(13, std::vector<uint32_t>(verts.size(), UINT32_MAX));
    auto add_vert = [&](int mid, uint32_t vi) -> uint32_t {
        uint32_t& dst = remap[mid][vi];
        if (dst != UINT32_MAX) return dst;
        auto& g = groups[mid];
        const auto& v = verts[vi];
        dst = static_cast<uint32_t>(g.positions.size());
        g.positions.push_back({v.px, v.py, v.pz});
        g.normals.push_back({v.nx, v.ny, v.nz});
        g.uvs.push_back({v.u, v.v});
        // Convert sRGB vertex color to linear RGB for glTF 2.0 COLOR_0 standard
        g.colors.push_back({std::pow(std::clamp(v.r, 0.0f, 1.0f), 2.2f),
                            std::pow(std::clamp(v.g, 0.0f, 1.0f), 2.2f),
                            std::pow(std::clamp(v.b, 0.0f, 1.0f), 2.2f)});
        return dst;
    };

    for (std::size_t i = 0; i + 2 < inds.size(); i += 3) {
        const uint32_t i0 = inds[i], i1 = inds[i + 1], i2 = inds[i + 2];
        const int mid = std::clamp(static_cast<int>(std::lround(verts[i0].mat_id)), 0, 12);
        auto& g = groups[mid];
        g.indices.push_back(add_vert(mid, i0));
        g.indices.push_back(add_vert(mid, i1));
        g.indices.push_back(add_vert(mid, i2));
    }

    std::size_t total_v = 0, total_t = 0;
    for (const auto& g : groups) {
        total_v += g.positions.size();
        total_t += g.indices.size() / 3u;
    }
    if (out_vertices) *out_vertices = total_v;
    if (out_triangles) *out_triangles = total_t;
    return io::write_multi_material_glb(glb_path, groups, out_error);
}

} // namespace sx::viewport
