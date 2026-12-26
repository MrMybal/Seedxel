#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/process.hpp"
#include "sx/graph/graph.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/runtime.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <cstdint>
#include <unordered_map>

namespace sx::graph {

namespace {

// Runs fn(first_row, end_row) over the rows of an image or of a heightfield, about 16k cells at a time.
template <class Fn>
void parallel_rows(uint32_t width, uint32_t height, const Fn& fn) {
    parallel_for(0, height, std::max<std::size_t>(1u, 16384u / std::max(1u, width)), [&](std::size_t begin, std::size_t end) {
        fn(static_cast<uint32_t>(begin), static_cast<uint32_t>(end));
    });
}

// ---------------------------------------------------------------------------------------------
// CPU reference of shaders/terrain_height.slang. It must stay a line-by-line port of the shader
// (gradient noise, octave rotation, domain warp, ridge feedback, world origin / reference span):
// a graph cooked without a GPU has to describe the same terrain, and tiled worlds rely on
// origin_x / origin_z being honoured on both paths. Results match the GPU up to float rounding
// of sin/cos, not bit for bit.
// ---------------------------------------------------------------------------------------------
struct CpuVec2 {
    float x = 0.0f;
    float y = 0.0f;
};

CpuVec2 cpu_grad_2d(int32_t x, int32_t y, uint32_t seed) {
    const uint32_t h = hash_u32(static_cast<uint32_t>(x) * 374761393u ^
                                static_cast<uint32_t>(y) * 668265263u ^
                                seed * 2246822519u);
    const float angle = static_cast<float>(h & 0x00FFFFFFu) * (6.28318530718f / 16777216.0f);
    return {std::cos(angle), std::sin(angle)};
}

float cpu_gradient_noise(float px, float py, uint32_t seed) {
    // Keep the lattice index inside int32 even for absurd frequencies / origins.
    px = std::clamp(px, -1.0e9f, 1.0e9f);
    py = std::clamp(py, -1.0e9f, 1.0e9f);
    const float flx = std::floor(px);
    const float fly = std::floor(py);
    const int32_t ix = static_cast<int32_t>(flx);
    const int32_t iy = static_cast<int32_t>(fly);
    const float fx = px - flx;
    const float fy = py - fly;
    const float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    const float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);

    const CpuVec2 g00 = cpu_grad_2d(ix, iy, seed);
    const CpuVec2 g10 = cpu_grad_2d(ix + 1, iy, seed);
    const CpuVec2 g01 = cpu_grad_2d(ix, iy + 1, seed);
    const CpuVec2 g11 = cpu_grad_2d(ix + 1, iy + 1, seed);

    const float n00 = g00.x * fx + g00.y * fy;
    const float n10 = g10.x * (fx - 1.0f) + g10.y * fy;
    const float n01 = g01.x * fx + g01.y * (fy - 1.0f);
    const float n11 = g11.x * (fx - 1.0f) + g11.y * (fy - 1.0f);

    const float nx0 = n00 + (n10 - n00) * ux;
    const float nx1 = n01 + (n11 - n01) * ux;
    return (nx0 + (nx1 - nx0) * uy) * 0.5f + 0.5f;
}

CpuVec2 cpu_rot_octave(float px, float py) {
    return {0.80f * px - 0.60f * py, 0.60f * px + 0.80f * py};
}

float cpu_fbm_simple(float px, float py, uint32_t seed, uint32_t octs) {
    float s = 0.0f;
    float a = 0.5f;
    float norm = 0.0f;
    for (uint32_t i = 0; i < octs; ++i) {
        s += cpu_gradient_noise(px, py, seed + i * 7919u) * a;
        norm += a;
        const CpuVec2 r = cpu_rot_octave(px * 2.02f, py * 2.02f);
        px = r.x + 17.3f;
        py = r.y + 31.7f;
        a *= 0.5f;
    }
    return norm > 0.0f ? (s / norm) : 0.0f;
}

void generate_terrain_cpu(const gpu::TerrainGpuParams& p, std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(p.width) * p.height);
    const uint32_t octs = std::clamp(p.octaves, 1u, 12u);
    const float rw = std::clamp(p.ridge_weight, 0.0f, 1.0f);
    const float ref_span = p.ref_world_size > 1e-3f ? p.ref_world_size : std::max(1.0f, p.world_size);
    // World lattice: (integer cell index) * cell size, see the shader.
    const float cell_x = p.world_size / std::max(1.0f, static_cast<float>(p.width - 1));
    const float cell_z = p.world_size / std::max(1.0f, static_cast<float>(p.height - 1));
    parallel_rows(p.width, p.height, [&](uint32_t row_begin, uint32_t row_end) {
        for (uint32_t y = row_begin; y < row_end; ++y) {
            const float world_z = p.origin_z + static_cast<float>(static_cast<int32_t>(y) + p.origin_cell_z) * cell_z;
            for (uint32_t x = 0; x < p.width; ++x) {
                const float world_x = p.origin_x + static_cast<float>(static_cast<int32_t>(x) + p.origin_cell_x) * cell_x;
                float px = (world_x / ref_span) * p.frequency;
                float py = (world_z / ref_span) * p.frequency;

                // Domain warping (same offsets and seeds as the shader).
                if (p.warp_strength > 1e-4f) {
                    const float wx = cpu_fbm_simple(px * 0.75f + 5.2f, py * 0.75f + 1.3f, p.seed + 31337u, 3u) * 2.0f - 1.0f;
                    const float wy = cpu_fbm_simple(px * 0.75f + 9.7f, py * 0.75f + 8.4f, p.seed + 65521u, 3u) * 2.0f - 1.0f;
                    px += wx * p.warp_strength;
                    py += wy * p.warp_strength;
                }

                float sum = 0.0f;
                float amp = 1.0f;
                float norm = 0.0f;
                float weight = 1.0f;
                for (uint32_t o = 0; o < octs; ++o) {
                    const float n = cpu_gradient_noise(px, py, p.seed + o * 1013u);
                    float ridge = 1.0f - std::abs(n * 2.0f - 1.0f);
                    ridge = ridge * ridge * weight;
                    weight = std::clamp(ridge * 1.4f, 0.25f, 1.0f);

                    const float s = n + (ridge - n) * rw;
                    sum += s * amp;
                    norm += amp;

                    const CpuVec2 r = cpu_rot_octave(px * p.lacunarity, py * p.lacunarity);
                    px = r.x + 13.1f;
                    py = r.y + 7.9f;
                    amp *= p.gain;
                }
                out[static_cast<std::size_t>(y) * p.width + x] = (norm > 0.0f ? (sum / norm) : 0.0f) * p.amplitude;
            }
        }
    });
}

// Reads a finite number from a JSON object field; anything else (missing, string, null, NaN) -> fallback.
float json_number_or(const nlohmann::json& obj, const char* key, float fallback) {
    if (!obj.is_object()) return fallback;
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number()) return fallback;
    const float v = it->get<float>();
    return std::isfinite(v) ? v : fallback;
}

// Existing CPU copy of a mask layer (downloading it when it only lives in VRAM), or zeros.
std::vector<float> copy_layer_or_zero(const Heightfield& hf, const std::string& name, const EvalContext& ctx,
                                      uint64_t* download_bytes) {
    const std::size_t count = static_cast<std::size_t>(hf.width) * hf.height;
    if (hf.hybrid_layer(name)) {
        if (auto col = resolve_heightfield_cpu(hf, name, ctx, download_bytes)) {
            if (col->size() == count) return *col;
        }
    }
    return std::vector<float>(count, 0.0f);
}

// Bilinear sample of a W x H float layer at normalized (u, v) in [0, 1].
float sample_layer_bilinear(const std::vector<float>& col, uint32_t w, uint32_t h, float u, float v) {
    if (w == 0u || h == 0u || col.size() < static_cast<std::size_t>(w) * h) return 0.0f;
    const float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(w - 1u);
    const float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(h - 1u);
    const uint32_t x0 = std::min(w - 1u, static_cast<uint32_t>(fx));
    const uint32_t y0 = std::min(h - 1u, static_cast<uint32_t>(fy));
    const uint32_t x1 = std::min(w - 1u, x0 + 1u);
    const uint32_t y1 = std::min(h - 1u, y0 + 1u);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float a = col[static_cast<std::size_t>(y0) * w + x0];
    const float b = col[static_cast<std::size_t>(y0) * w + x1];
    const float c = col[static_cast<std::size_t>(y1) * w + x0];
    const float d = col[static_cast<std::size_t>(y1) * w + x1];
    return (a + (b - a) * tx) * (1.0f - ty) + (c + (d - c) * tx) * ty;
}

Vec3f elevation_palette_cpu(float t) {
    auto lerp3 = [](const Vec3f& a, const Vec3f& b, float k) -> Vec3f {
        return {a.x + (b.x - a.x) * k, a.y + (b.y - a.y) * k, a.z + (b.z - a.z) * k};
    };
    const Vec3f water{0.09f, 0.24f, 0.42f};
    const Vec3f valley{0.20f, 0.42f, 0.22f};
    const Vec3f highland{0.45f, 0.43f, 0.32f};
    const Vec3f rock{0.52f, 0.50f, 0.49f};
    const Vec3f snow{0.93f, 0.95f, 0.98f};

    if (t < 0.15f) return lerp3(water, valley, t / 0.15f);
    if (t < 0.45f) return lerp3(valley, highland, (t - 0.15f) / 0.30f);
    if (t < 0.78f) return lerp3(highland, rock, (t - 0.45f) / 0.33f);
    return lerp3(rock, snow, std::clamp((t - 0.78f) / 0.22f, 0.0f, 1.0f));
}

void render_preview_cpu(const gpu::PreviewGpuParams& p,
                        const std::vector<float>& values,
                        std::vector<uint8_t>& out_rgba) {
    out_rgba.resize(static_cast<std::size_t>(p.width) * p.height * 4u);
    auto sample = [&](int32_t x, int32_t y) -> float {
        const int32_t cx = std::clamp(x, 0, static_cast<int32_t>(p.width) - 1);
        const int32_t cy = std::clamp(y, 0, static_cast<int32_t>(p.height) - 1);
        return values[static_cast<std::size_t>(cy) * p.width + static_cast<std::size_t>(cx)];
    };

    const Vec3f sun_dir = normalize({
        std::cos(p.sun_azimuth) * std::cos(p.sun_elevation),
        std::sin(p.sun_elevation),
        std::sin(p.sun_azimuth) * std::cos(p.sun_elevation),
    });
    const float range = std::max(1e-4f, p.max_height - p.min_height);

    parallel_rows(p.width, p.height, [&](uint32_t row_begin, uint32_t row_end) {
        for (uint32_t y = row_begin; y < row_end; ++y) {
            for (uint32_t x = 0; x < p.width; ++x) {
                const int32_t ix = static_cast<int32_t>(x);
                const int32_t iy = static_cast<int32_t>(y);
                const float vc = sample(ix, iy);
                const float norm_v = std::clamp((vc - p.min_height) / range, 0.0f, 1.0f);
                Vec3f col{norm_v, norm_v, norm_v};
                if (p.viz_mode == 0u) {
                    const float dx = (sample(ix + 1, iy) - sample(ix - 1, iy)) / std::max(1e-4f, 2.0f * p.cell_size);
                    const float dy = (sample(ix, iy + 1) - sample(ix, iy - 1)) / std::max(1e-4f, 2.0f * p.cell_size);
                    const Vec3f n = normalize({-dx, 1.0f, -dy});
                    const float ndl = std::clamp(n.x * sun_dir.x + n.y * sun_dir.y + n.z * sun_dir.z, 0.0f, 1.0f);
                    const float light = 0.22f + 0.78f * ndl;
                    col = elevation_palette_cpu(norm_v) * light;
                }
                const std::size_t idx = (static_cast<std::size_t>(y) * p.width + x) * 4u;
                out_rgba[idx + 0] = static_cast<uint8_t>(std::clamp(col.x, 0.0f, 1.0f) * 255.0f + 0.5f);
                out_rgba[idx + 1] = static_cast<uint8_t>(std::clamp(col.y, 0.0f, 1.0f) * 255.0f + 0.5f);
                out_rgba[idx + 2] = static_cast<uint8_t>(std::clamp(col.z, 0.0f, 1.0f) * 255.0f + 0.5f);
                out_rgba[idx + 3] = 255u;
            }
        }
    });
}

void draw_disk_rgba8(std::vector<uint8_t>& rgba,
                     uint32_t width,
                     uint32_t height,
                     int32_t cx,
                     int32_t cy,
                     int32_t radius,
                     uint8_t r,
                     uint8_t g,
                     uint8_t b) {
    for (int32_t dy = -radius; dy <= radius; ++dy) {
        for (int32_t dx = -radius; dx <= radius; ++dx) {
            if (dx * dx + dy * dy > radius * radius + 1) continue;
            const int32_t x = cx + dx;
            const int32_t y = cy + dy;
            if (x >= 0 && x < static_cast<int32_t>(width) && y >= 0 && y < static_cast<int32_t>(height)) {
                const std::size_t idx = (static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)) * 4u;
                rgba[idx + 0] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
                rgba[idx + 3] = 255u;
            }
        }
    }
}

void draw_line_rgba8(std::vector<uint8_t>& rgba,
                     uint32_t width,
                     uint32_t height,
                     int32_t x0,
                     int32_t y0,
                     int32_t x1,
                     int32_t y1,
                     int32_t thickness,
                     uint8_t r,
                     uint8_t g,
                     uint8_t b) {
    const int32_t dx = x1 - x0;
    const int32_t dy = y1 - y0;
    const int32_t steps = std::max(1, std::max(std::abs(dx), std::abs(dy)));
    for (int32_t i = 0; i <= steps; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(steps);
        const int32_t x = static_cast<int32_t>(std::round(static_cast<float>(x0) + static_cast<float>(dx) * t));
        const int32_t y = static_cast<int32_t>(std::round(static_cast<float>(y0) + static_cast<float>(dy) * t));
        draw_disk_rgba8(rgba, width, height, x, y, thickness, r, g, b);
    }
}

struct DotStyle {
    int32_t radius = -1; // Negative: not drawn
    uint8_t r = 0, g = 0, b = 0;
};

// How the instances of a prototype appear in the preview. Grass is too dense to be readable, buildings are drawn
// from their footprint and street furniture is smaller than a pixel.
DotStyle preview_style(const InstancePrototype& p) {
    const auto named = [&](const char* text) { return p.name.find(text) != std::string::npos; };
    if (p.category == "canopy_tree") {
        if (named("Pine")) return {1, 24u, 118u, 52u};
        if (named("Cypress")) return {1, 30u, 92u, 70u};
        if (named("Birch")) return {1, 122u, 168u, 58u};
        if (named("Maple")) return {1, 196u, 104u, 38u};
        return {1, 56u, 152u, 48u};
    }
    if (p.category == "understory_shrub") return {0, 128u, 198u, 62u};
    if (p.category == "rock") return {0, 185u, 175u, 165u};
    if (p.category == "dead_tree") return {0, 158u, 146u, 130u};
    if (p.category == "stump" || p.category == "fallen_log") return {0, 118u, 84u, 54u};
    if (p.category == "grass_tuft" || p.stratum >= 3u) return {};
    return {0, 56u, 152u, 48u};
}

void overlay_points_rgba8(const GeometryContainer& geo,
                          uint32_t width,
                          uint32_t height,
                          std::vector<uint8_t>& rgba) {
    if (!geo.heightfield) return;
    const auto& hf = *geo.heightfield;
    const float inv_wx = 1.0f / std::max(1e-4f, hf.world_size_x);
    const float inv_wz = 1.0f / std::max(1e-4f, hf.world_size_z);

    // 1. Render multi-strata foliage instances (if present) or fallback to raw point cloud.
    if (geo.instances && !geo.instances->empty()) {
        const auto& inst = *geo.instances;
        std::unordered_map<uint32_t, DotStyle> styles;
        for (const auto& proto : inst.prototypes) styles.emplace(proto.id, preview_style(proto));
        for (std::size_t i = 0; i < inst.count(); ++i) {
            const auto style = i < inst.prototype_ids.size() ? styles.find(inst.prototype_ids[i]) : styles.end();
            if (style == styles.end() || style->second.radius < 0) continue;
            const DotStyle& s = style->second;
            const auto& pt = inst.positions[i];
            const int32_t px = static_cast<int32_t>(pt.x * inv_wx * static_cast<float>(width - 1));
            const int32_t py = static_cast<int32_t>(pt.z * inv_wz * static_cast<float>(height - 1));
            draw_disk_rgba8(rgba, width, height, px, py, s.radius, s.r, s.g, s.b);
        }
    } else if (geo.points && geo.points->positions) {
        for (const auto& pt : *geo.points->positions) {
            const int32_t px = static_cast<int32_t>(pt.x * inv_wx * static_cast<float>(width - 1));
            const int32_t py = static_cast<int32_t>(pt.z * inv_wz * static_cast<float>(height - 1));
            draw_disk_rgba8(rgba, width, height, px, py, 1, 245u, 85u, 40u);
        }
    }

    // 2. Render CurveNetwork roads & bridges on top for clear topological visibility.
    if (geo.curves && !geo.curves->empty()) {
        for (const auto& edge : geo.curves->edges) {
            uint8_t r = 215u, g = 215u, b = 220u;
            int32_t thick = 1;
            if (edge.is_bridge) {
                r = 60u; g = 225u; b = 250u; thick = 2;
            } else if (edge.road_class == RoadClass::Highway) {
                r = 255u; g = 205u; b = 65u; thick = 2;
            } else if (edge.road_class == RoadClass::Avenue) {
                r = 240u; g = 236u; b = 220u; thick = 1;
            } else {
                r = 185u; g = 185u; b = 195u; thick = 1;
            }
            for (std::size_t s = 1; s < edge.samples.size(); ++s) {
                const auto& a = edge.samples[s - 1];
                const auto& c = edge.samples[s];
                const int32_t x0 = static_cast<int32_t>(a.x * inv_wx * static_cast<float>(width - 1));
                const int32_t y0 = static_cast<int32_t>(a.z * inv_wz * static_cast<float>(height - 1));
                const int32_t x1 = static_cast<int32_t>(c.x * inv_wx * static_cast<float>(width - 1));
                const int32_t y1 = static_cast<int32_t>(c.z * inv_wz * static_cast<float>(height - 1));
                draw_line_rgba8(rgba, width, height, x0, y0, x1, y1, thick, r, g, b);
            }
        }
    }

    // 3. Render City Buildings (oriented footprints colored by zone: Downtown, Commercial, Residential)
    if (geo.city && !geo.city->empty()) {
        for (const auto& b : geo.city->buildings) {
            uint8_t r = 215u, g = 125u, bl = 90u; // Residential terracotta
            if (b.zone == BuildingZone::Downtown) { r = 175u; g = 135u; bl = 235u; }
            else if (b.zone == BuildingZone::Commercial) { r = 238u; g = 178u; bl = 75u; }

            const float hw = b.width_m * 0.5f;
            const float hd = b.depth_m * 0.5f;
            const Vec3f corners[4] = {
                b.local_to_world({-hw, 0.0f, -hd}),
                b.local_to_world({hw, 0.0f, -hd}),
                b.local_to_world({hw, 0.0f, hd}),
                b.local_to_world({-hw, 0.0f, hd}),
            };
            // Draw filled interior via center + perimeter outline
            const int32_t cx = static_cast<int32_t>(b.center.x * inv_wx * static_cast<float>(width - 1));
            const int32_t cy = static_cast<int32_t>(b.center.z * inv_wz * static_cast<float>(height - 1));
            const int32_t approx_r = std::max(2, static_cast<int32_t>(std::min(hw, hd) * inv_wx * static_cast<float>(width)));
            draw_disk_rgba8(rgba, width, height, cx, cy, approx_r, r, g, bl);
            for (int c = 0; c < 4; ++c) {
                const auto& a = corners[c];
                const auto& d = corners[(c + 1) % 4];
                const int32_t x0 = static_cast<int32_t>(a.x * inv_wx * static_cast<float>(width - 1));
                const int32_t y0 = static_cast<int32_t>(a.z * inv_wz * static_cast<float>(height - 1));
                const int32_t x1 = static_cast<int32_t>(d.x * inv_wx * static_cast<float>(width - 1));
                const int32_t y1 = static_cast<int32_t>(d.z * inv_wz * static_cast<float>(height - 1));
                draw_line_rgba8(rgba, width, height, x0, y0, x1, y1, 0, 35u, 30u, 40u);
            }
        }
    }

    // 4. Render high-accumulation cm micro-details (wind-trapped autumn leaves & puddles)
    if (geo.micro_details && !geo.micro_details->empty()) {
        const auto& md = *geo.micro_details;
        for (std::size_t i = 0; i < md.count(); ++i) {
            const auto k = md.kinds[i];
            if (k == MicroDetailKind::FallenLeaf && md.accumulation_weight[i] > 0.7f) {
                const int32_t px = static_cast<int32_t>(md.positions[i].x * inv_wx * static_cast<float>(width - 1));
                const int32_t py = static_cast<int32_t>(md.positions[i].z * inv_wz * static_cast<float>(height - 1));
                draw_disk_rgba8(rgba, width, height, px, py, 0, 245u, 140u, 35u);
            } else if (k == MicroDetailKind::Puddle) {
                const int32_t px = static_cast<int32_t>(md.positions[i].x * inv_wx * static_cast<float>(width - 1));
                const int32_t py = static_cast<int32_t>(md.positions[i].z * inv_wz * static_cast<float>(height - 1));
                draw_disk_rgba8(rgba, width, height, px, py, 0, 45u, 155u, 240u);
            }
        }
    }
}

// Sets to 1 every cell whose centre lies within `radius` of the segment a-b, all in metres from the first cell.
void stamp_segment(std::vector<float>& mask, uint32_t w, uint32_t h, float cell_x, float cell_z,
                   const Vec2f& a, const Vec2f& b, float radius) {
    const float length = std::hypot(b.x - a.x, b.y - a.y);
    const float dir_x = length > 1e-6f ? (b.x - a.x) / length : 0.0f;
    const float dir_z = length > 1e-6f ? (b.y - a.y) / length : 0.0f;
    const float top = std::max(0.0f, std::ceil((std::min(a.y, b.y) - radius) / cell_z));
    const float bottom = std::min(static_cast<float>(h - 1u), std::floor((std::max(a.y, b.y) + radius) / cell_z));
    for (float row = top; row <= bottom; row += 1.0f) {
        const float z = row * cell_z;
        // The corridor is convex: it meets a row in one interval, the union of its two round ends...
        float x0 = std::numeric_limits<float>::infinity(), x1 = -x0;
        for (const Vec2f& c : {a, b}) {
            const float half2 = radius * radius - (z - c.y) * (z - c.y);
            if (half2 < 0.0f) continue;
            x0 = std::min(x0, c.x - std::sqrt(half2));
            x1 = std::max(x1, c.x + std::sqrt(half2));
        }
        // ... and of the rectangle between them: 0 <= along <= length, |across| <= radius.
        float r0 = -std::numeric_limits<float>::infinity(), r1 = -r0;
        const auto clip = [&](float slope, float offset, float low, float high) {
            if (std::abs(slope) < 1e-6f) {
                if (offset < low || offset > high) r1 = -std::numeric_limits<float>::infinity();
                return;
            }
            const float p = (low - offset) / slope, q = (high - offset) / slope;
            r0 = std::max(r0, std::min(p, q));
            r1 = std::min(r1, std::max(p, q));
        };
        clip(dir_x, (z - a.y) * dir_z, 0.0f, length);
        clip(dir_z, -(z - a.y) * dir_x, -radius, radius);
        if (length > 1e-6f && r0 <= r1) {
            x0 = std::min(x0, a.x + r0);
            x1 = std::max(x1, a.x + r1);
        }
        const float first = std::max(0.0f, std::ceil(x0 / cell_x));
        const float last = std::min(static_cast<float>(w - 1u), std::floor(x1 / cell_x));
        if (first > last) continue;
        const std::size_t offset = static_cast<std::size_t>(row) * w;
        std::fill(mask.begin() + static_cast<std::ptrdiff_t>(offset + static_cast<std::size_t>(first)),
                  mask.begin() + static_cast<std::ptrdiff_t>(offset + static_cast<std::size_t>(last) + 1u), 1.0f);
    }
}

std::string layer_name_for_viz(uint32_t viz_mode) {
    switch (viz_mode) {
        case 2u: return "slope";
        case 3u: return "flow";
        case 4u: return "curvature";
        default: return "height";
    }
}

} // namespace

bool render_geometry_preview_rgba8(const GeometryContainer& geo,
                                   const EvalContext& ctx,
                                   uint32_t& out_width,
                                   uint32_t& out_height,
                                   std::vector<uint8_t>& out_rgba8,
                                   bool* used_gpu_out,
                                   double* gpu_ms_out,
                                   std::string* error_out,
                                   uint32_t viz_mode) {
    if (!geo.heightfield || geo.heightfield->empty()) {
        if (error_out) *error_out = "No heightfield available to render preview";
        return false;
    }
    const auto& hf = *geo.heightfield;
    std::string target_layer = layer_name_for_viz(viz_mode);
    if (!hf.hybrid_layer(target_layer)) {
        target_layer = "height";
        viz_mode = 0u;
    }

    // Compute min/max range (if CPU mirror exists use exact stats; otherwise use sensible layer defaults to avoid PCIe readback!).
    float min_v = 0.0f;
    float max_v = 120.0f;
    if (viz_mode == 2u) {
        min_v = 0.0f;
        max_v = 1.0f;
    } else if (viz_mode == 4u) {
        min_v = -1.0f;
        max_v = 1.0f;
    } else if (auto cpu_col = hf.layer(target_layer)) {
        const auto st = hf.compute_stats(target_layer);
        min_v = st.min_value;
        max_v = st.max_value;
    } else if (ctx.gpu && ctx.gpu->is_ready()) {
        // One-time lazy stats check for height/flow framing
        if (auto dl = ctx.gpu->ensure_layer_on_cpu(hf, target_layer)) {
            const auto st = hf.compute_stats(target_layer);
            min_v = st.min_value;
            max_v = st.max_value;
        }
    }

    gpu::PreviewGpuParams p;
    p.width = hf.width;
    p.height = hf.height;
    p.min_height = min_v;
    p.max_height = max_v;
    p.cell_size = hf.cell_size_x();
    p.viz_mode = viz_mode;

    out_width = hf.width;
    out_height = hf.height;

    bool used_gpu = false;
    double gpu_ms = 0.0;
    if (ctx.gpu && ctx.gpu->is_ready()) {
        std::string gpu_err;
        if (auto gpu_buf = ctx.gpu->ensure_layer_on_gpu(hf, target_layer, nullptr, &gpu_err)) {
            if (ctx.gpu->run_heightfield_preview_gpu_resident(p, gpu_buf, out_rgba8, nullptr, &gpu_ms, &gpu_err)) {
                used_gpu = true;
            } else if (!ctx.allow_cpu_fallback) {
                if (error_out) *error_out = gpu_err;
                return false;
            }
        }
    }
    if (!used_gpu) {
        auto col = resolve_heightfield_cpu(hf, target_layer, ctx, nullptr, error_out);
        if (!col) return false;
        render_preview_cpu(p, *col, out_rgba8);
    }

    if (viz_mode == 0u) {
        overlay_points_rgba8(geo, out_width, out_height, out_rgba8);
    }

    if (used_gpu_out) *used_gpu_out = used_gpu;
    if (gpu_ms_out) *gpu_ms_out = gpu_ms;
    return true;
}

OperatorRegistry OperatorRegistry::create_default() {
    OperatorRegistry reg;

    // 1. terrain.generate_gpu (100% GPU-resident VRAM output!)
    reg.register_op({
        "terrain.generate_gpu",
        "Terrain",
        "Generates an organic domain-warped multi-fractal heightfield directly in VRAM on Vulkan GPU via Slang.",
        0,
        1,
        {
            {"width", "Width", "Grid width in samples", int64_t{512}},
            {"height", "Height", "Grid height in samples", int64_t{512}},
            {"world_size", "World Size (m)", "Physical terrain span in meters", 1024.0},
            {"seed", "Seed", "Deterministic RNG seed", int64_t{1337}},
            {"octaves", "Octaves", "Fractal octaves (1-12)", int64_t{7}},
            {"frequency", "Frequency", "Base spatial frequency", 3.5},
            {"amplitude", "Amplitude (m)", "Maximum elevation amplitude", 160.0},
            {"lacunarity", "Lacunarity", "Frequency multiplier per octave", 2.05},
            {"gain", "Gain", "Amplitude multiplier per octave", 0.5},
            {"ridge_weight", "Ridge Weight", "Blend between FBM (0) and ridged peaks (1)", 0.45},
            {"warp_strength", "Domain Warp", "Organic mountain folding strength", 0.35},
            {"origin_x", "World Origin X (m)", "Tile X origin in meters for seamless tiled worlds", 0.0},
            {"origin_z", "World Origin Z (m)", "Tile Z origin in meters for seamless tiled worlds", 0.0},
            {"origin_cell_x", "Origin Cell X", "Integer offset of the first column on the world lattice, in cells (added to origin_x). Tiled cooks use it so overlapping tiles sample bit-identical positions", int64_t{0}},
            {"origin_cell_z", "Origin Cell Z", "Integer offset of the first row on the world lattice, in cells (added to origin_z)", int64_t{0}},
            {"ref_world_size", "Reference Span (m)", "Noise frequency reference span (0 = use world_size)", 0.0},
            {"prefer_gpu", "Prefer GPU", "Execute on Vulkan GPU and keep resident in VRAM", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext& ctx) -> OpResult {
            OpResult res;
            gpu::TerrainGpuParams p;
            p.width = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "width", 512), 16, 4096));
            p.height = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "height", 512), 16, 4096));
            p.seed = static_cast<uint32_t>(param_i64(node, "seed", 1337));
            p.octaves = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "octaves", 7), 1, 12));
            // Parameters come from graph files / agents: keep every one finite and inside the range
            // where the fractal stays well defined (param_f64 already maps NaN to the default).
            p.frequency = static_cast<float>(std::clamp(param_f64(node, "frequency", 3.5), 1.0e-3, 1024.0));
            p.amplitude = static_cast<float>(std::clamp(param_f64(node, "amplitude", 160.0), -1.0e5, 1.0e5));
            p.lacunarity = static_cast<float>(std::clamp(param_f64(node, "lacunarity", 2.05), 1.0, 8.0));
            p.gain = static_cast<float>(std::clamp(param_f64(node, "gain", 0.5), 0.0, 1.0));
            p.ridge_weight = static_cast<float>(std::clamp(param_f64(node, "ridge_weight", 0.45), 0.0, 1.0));
            p.warp_strength = static_cast<float>(std::clamp(param_f64(node, "warp_strength", 0.35), 0.0, 8.0));
            p.world_size = static_cast<float>(std::clamp(param_f64(node, "world_size", 1024.0), 1.0, 1.0e7));
            const float ref_span = static_cast<float>(std::clamp(param_f64(node, "ref_world_size", 0.0), 0.0, 1.0e7));
            p.ref_world_size = ref_span > 1e-3f ? ref_span : p.world_size;
            p.origin_x = static_cast<float>(std::clamp(param_f64(node, "origin_x", 0.0), -1.0e9, 1.0e9));
            p.origin_z = static_cast<float>(std::clamp(param_f64(node, "origin_z", 0.0), -1.0e9, 1.0e9));
            // Kept well inside the range where float(int) is exact.
            p.origin_cell_x = static_cast<int32_t>(std::clamp<int64_t>(param_i64(node, "origin_cell_x", 0), -8000000, 8000000));
            p.origin_cell_z = static_cast<int32_t>(std::clamp<int64_t>(param_i64(node, "origin_cell_z", 0), -8000000, 8000000));

            auto hf = std::make_shared<Heightfield>();
            hf->width = p.width;
            hf->height = p.height;
            hf->world_size_x = p.world_size;
            hf->world_size_z = p.world_size;

            const bool prefer_gpu = param_bool(node, "prefer_gpu", true);
            if (prefer_gpu && ctx.gpu && ctx.gpu->is_ready()) {
                std::shared_ptr<gpu::GpuBuffer> gpu_h;
                std::string gpu_err;
                if (ctx.gpu->run_terrain_height_gpu_resident(p, gpu_h, &res.gpu_ms, &gpu_err)) {
                    res.used_gpu = true;
                    hf->set_gpu_layer("height", std::move(gpu_h), static_cast<std::size_t>(p.width) * p.height);
                } else if (!ctx.allow_cpu_fallback) {
                    res.error = gpu_err;
                    return res;
                }
            }
            if (!res.used_gpu) {
                std::vector<float> heights;
                generate_terrain_cpu(p, heights);
                hf->set_layer("height", std::move(heights));
            }

            res.output.heightfield = std::move(hf);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. terrain.erode_gpu (VRAM ping-pong thermal + hydraulic erosion, 0 PCIe copies from GPU terrain!)
    reg.register_op({
        "terrain.erode_gpu",
        "Terrain",
        "Runs iterative GPU thermal & hydraulic erosion in VRAM (ping-pong). Hydraulic passes route water downhill, carry sediment (bed material is conserved) and write the drainage to a 'flow' layer.",
        1,
        1,
        {
            {"thermal_iterations", "Thermal Iterations", "Talus relaxation passes on GPU", int64_t{30}},
            {"talus_angle_deg", "Talus Angle (deg)", "Angle of repose for scree slopes", 34.0},
            {"thermal_rate", "Thermal Rate", "Material transfer speed", 0.35},
            {"hydraulic_iterations", "Hydraulic Iterations", "Hydraulic passes on GPU; water travels one cell per pass, so this is also how far upstream drainage is collected", int64_t{40}},
            {"rain_rate", "Rain Rate", "Water input per pass", 0.018},
            {"sediment_capacity", "Sediment Capacity", "Erosion stream power multiplier", 2.4},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "terrain.erode_gpu requires a heightfield on input 0";
                return res;
            }
            if (!ctx.gpu || !ctx.gpu->is_ready()) {
                res.error = "terrain.erode_gpu requires an active Vulkan GPU";
                return res;
            }

            const auto& in_hf = *inputs[0].heightfield;
            auto in_gpu = ctx.gpu->ensure_layer_on_gpu(in_hf, "height", &res.pcie_upload_bytes, &res.error);
            if (!in_gpu) return res;

            std::shared_ptr<gpu::GpuBuffer> out_h;
            std::shared_ptr<gpu::GpuBuffer> out_flow;
            if (!ctx.gpu->run_terrain_erosion_gpu_resident(
                    in_hf.width,
                    in_hf.height,
                    in_hf.cell_size_x(),
                    static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "thermal_iterations", 30), 0, 500)),
                    // tan() needs an angle strictly below 90 deg, and the explicit 8-neighbour talus
                    // relaxation diverges once a cell can shed more than its excess in one pass.
                    static_cast<float>(std::clamp(param_f64(node, "talus_angle_deg", 34.0), 1.0, 85.0)),
                    static_cast<float>(std::clamp(param_f64(node, "thermal_rate", 0.35), 0.0, 1.0)),
                    static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "hydraulic_iterations", 40), 0, 500)),
                    static_cast<float>(std::clamp(param_f64(node, "rain_rate", 0.018), 0.0, 1.0)),
                    static_cast<float>(std::clamp(param_f64(node, "sediment_capacity", 2.4), 0.0, 50.0)),
                    in_gpu,
                    out_h,
                    out_flow,
                    &res.gpu_ms,
                    &res.error)) {
                return res;
            }

            auto hf = std::make_shared<Heightfield>(in_hf);
            const std::size_t count = static_cast<std::size_t>(in_hf.width) * in_hf.height;
            hf->set_gpu_layer("height", std::move(out_h), count);
            hf->set_gpu_layer("flow", std::move(out_flow), count);
            res.output = inputs[0];
            res.output.heightfield = std::move(hf);
            res.used_gpu = true;
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 3. terrain.masks_gpu (0 PCIe copies from GPU terrain/erosion!)
    reg.register_op({
        "terrain.masks_gpu",
        "Terrain",
        "Extracts 'slope' and 'curvature' mask layers directly in VRAM via Slang compute.",
        1,
        1,
        {},
        [](const NodeInstance&, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "terrain.masks_gpu requires a heightfield on input 0";
                return res;
            }
            if (!ctx.gpu || !ctx.gpu->is_ready()) {
                res.error = "terrain.masks_gpu requires an active Vulkan GPU";
                return res;
            }

            const auto& in_hf = *inputs[0].heightfield;
            auto in_gpu = ctx.gpu->ensure_layer_on_gpu(in_hf, "height", &res.pcie_upload_bytes, &res.error);
            if (!in_gpu) return res;

            gpu::TerrainMasksGpuParams mp{};
            mp.width = in_hf.width;
            mp.height = in_hf.height;
            mp.cell_size = in_hf.cell_size_x();

            std::shared_ptr<gpu::GpuBuffer> slope_gpu;
            std::shared_ptr<gpu::GpuBuffer> curv_gpu;
            if (!ctx.gpu->run_terrain_masks_gpu_resident(mp, in_gpu, slope_gpu, curv_gpu, &res.gpu_ms, &res.error)) {
                return res;
            }

            auto hf = std::make_shared<Heightfield>(in_hf);
            const std::size_t count = static_cast<std::size_t>(in_hf.width) * in_hf.height;
            hf->set_gpu_layer("slope", std::move(slope_gpu), count);
            hf->set_gpu_layer("curvature", std::move(curv_gpu), count);
            res.output = inputs[0];
            res.output.heightfield = std::move(hf);
            res.used_gpu = true;
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 4. terrain.remap
    reg.register_op({
        "terrain.remap",
        "Terrain",
        "Remaps heightfield elevation with power shaping, terracing, and sea-level clamping.",
        1,
        1,
        {
            {"scale", "Scale", "Height multiplier", 1.0},
            {"bias", "Bias", "Height offset in meters", 0.0},
            {"power", "Power", "Non-linear shaping exponent", 1.0},
            {"terrace_steps", "Terrace Steps", "0 disables terracing; >0 quantizes elevation", int64_t{0}},
            {"min_clamp", "Min Clamp", "Minimum elevation clamp", 0.0},
            {"input_min", "Input Min (m)", "Fixed input range start (input_min == input_max: use this heightfield's own min/max)", 0.0},
            {"input_max", "Input Max (m)", "Fixed input range end; set a fixed range for tiled worlds so every tile is shaped identically", 0.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "terrain.remap requires a heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto in_h = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!in_h) return res;

            // Bounded so that no product below leaves the range of a float.
            const auto bounded = [&](const char* name, double fallback) {
                return static_cast<float>(std::clamp(param_f64(node, name, fallback), -1e9, 1e9));
            };
            const float scale = bounded("scale", 1.0);
            const float bias = bounded("bias", 0.0);
            const float power = static_cast<float>(std::clamp(param_f64(node, "power", 1.0), 0.05, 1e6));
            const int64_t steps = std::clamp<int64_t>(param_i64(node, "terrace_steps", 0), 0, 1000000);
            const float min_clamp = bounded("min_clamp", 0.0);

            // The shaping curve is applied on a normalized elevation. Normalizing by this heightfield's
            // own min/max makes the result depend on the tile it was cooked in (visible seams in tiled
            // worlds), so a fixed input range can be given instead.
            const float in_min = bounded("input_min", 0.0);
            const float in_max = bounded("input_max", 0.0);
            float range_min = 0.0f;
            float range_max = 0.0f;
            if (in_max > in_min) {
                range_min = in_min;
                range_max = in_max;
            } else {
                float lo = std::numeric_limits<float>::infinity();
                float hi = -std::numeric_limits<float>::infinity();
                for (float hv : *in_h) {
                    if (hv < lo) lo = hv;
                    if (hv > hi) hi = hv;
                }
                if (!(lo <= hi)) { lo = 0.0f; hi = 0.0f; }
                range_min = lo;
                range_max = hi;
            }
            const float span = std::max(1e-4f, range_max - range_min);

            std::vector<float> out_h(in_h->size());
            for (std::size_t i = 0; i < in_h->size(); ++i) {
                float t = std::clamp(((*in_h)[i] - range_min) / span, 0.0f, 1.0f);
                t = std::pow(t, power);
                if (steps > 0) {
                    const float fs = static_cast<float>(steps);
                    t = std::floor(t * fs) / fs;
                }
                float h = (range_min + t * span) * scale + bias;
                if (h < min_clamp) h = min_clamp;
                out_h[i] = h;
            }

            auto hf = std::make_shared<Heightfield>(in_hf);
            hf->set_layer("height", std::move(out_h));
            res.output = inputs[0];
            res.output.heightfield = std::move(hf);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 5. slang.wrangle_heightfield (100% VRAM-to-VRAM with ZERO PCIe copies!)
    reg.register_op({
        "slang.wrangle_heightfield",
        "Compute",
        "Compiles custom Slang compute code at runtime and executes it VRAM-to-VRAM on Vulkan GPU.",
        1,
        1,
        {
            {"code", "Slang Code", "Slang compute shader body (bindings: 0=gHeightIn, 1=gHeightOut, push constants: width, height, param0, param1)",
             std::string(
                 "struct WrangleParams { uint width; uint height; float param0; float param1; };\n"
                 "[[vk::push_constant]] ConstantBuffer<WrangleParams> gP;\n"
                 "[[vk::binding(0, 0)]] StructuredBuffer<float> gHeightIn;\n"
                 "[[vk::binding(1, 0)]] RWStructuredBuffer<float> gHeightOut;\n"
                 "[shader(\"compute\")] [numthreads(16, 16, 1)]\n"
                 "void computeMain(uint3 tid : SV_DispatchThreadID) {\n"
                 "    if (tid.x >= gP.width || tid.y >= gP.height) return;\n"
                 "    uint idx = tid.y * gP.width + tid.x;\n"
                 "    gHeightOut[idx] = gHeightIn[idx] * gP.param0 + gP.param1;\n"
                 "}\n")},
            {"param0", "Param 0", "Float uniform param0", 1.0},
            {"param1", "Param 1", "Float uniform param1", 0.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "slang.wrangle_heightfield requires a heightfield on input 0";
                return res;
            }
            if (!ctx.gpu || !ctx.gpu->is_ready() || !ctx.slang) {
                res.error = "slang.wrangle_heightfield requires an active Vulkan GPU and SlangCompiler";
                return res;
            }

            const auto& in_hf = *inputs[0].heightfield;
            auto in_gpu = ctx.gpu->ensure_layer_on_gpu(in_hf, "height", &res.pcie_upload_bytes, &res.error);
            if (!in_gpu) return res;

            const std::string code = param_str(node, "code");
            const auto compiled = ctx.slang->compile_source_to_spirv(code, "computeMain", "spirv_1_5");
            if (!compiled.ok) {
                res.error = "Slang compile failed: " + compiled.diagnostics;
                return res;
            }

            const std::size_t count = static_cast<std::size_t>(in_hf.width) * in_hf.height;
            auto out_gpu = ctx.gpu->create_device_buffer(count * sizeof(float), &res.error);
            if (!out_gpu) return res;

            struct WranglePush {
                uint32_t width;
                uint32_t height;
                float param0;
                float param1;
            } push{
                in_hf.width,
                in_hf.height,
                static_cast<float>(param_f64(node, "param0", 1.0)),
                static_cast<float>(param_f64(node, "param1", 0.0)),
            };

            const uint32_t gx = (in_hf.width + 15u) / 16u;
            const uint32_t gy = (in_hf.height + 15u) / 16u;
            if (!ctx.gpu->dispatch_compute_buffers(compiled.spirv, "computeMain", gx, gy, 1u,
                                                   &push, sizeof(push), {in_gpu, out_gpu},
                                                   &res.gpu_ms, &res.error)) {
                return res;
            }

            auto hf = std::make_shared<Heightfield>(in_hf);
            hf->set_gpu_layer("height", std::move(out_gpu), count);
            res.output = inputs[0];
            res.output.heightfield = std::move(hf);
            res.used_gpu = true;
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 6. scatter.points
    reg.register_op({
        "scatter.points",
        "Foliage",
        "Deterministically scatters points on a heightfield filtered by elevation and slope.",
        1,
        1,
        {
            {"count", "Target Count", "Maximum candidate points", int64_t{3500}},
            {"seed", "Seed", "Deterministic RNG seed", int64_t{42}},
            {"min_height", "Min Height (m)", "Minimum valid elevation", 15.0},
            {"max_height", "Max Height (m)", "Maximum valid elevation", 130.0},
            {"max_slope_deg", "Max Slope (deg)", "Maximum terrain slope in degrees", 32.0},
            {"min_scale", "Min Scale", "Minimum point pscale", 0.75},
            {"max_scale", "Max Scale", "Maximum point pscale", 1.35},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "scatter.points requires a heightfield on input 0";
                return res;
            }

            const auto& hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            const uint32_t target = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "count", 3500), 1, 500000));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 42));
            const float min_h = static_cast<float>(param_f64(node, "min_height", 15.0));
            const float max_h = static_cast<float>(param_f64(node, "max_height", 130.0));
            const float max_slope_deg = static_cast<float>(std::clamp(param_f64(node, "max_slope_deg", 32.0), 0.0, 90.0));
            const float min_up_y = std::cos(max_slope_deg * 3.14159265f / 180.0f);
            const float min_s = static_cast<float>(param_f64(node, "min_scale", 0.75));
            const float max_s = static_cast<float>(param_f64(node, "max_scale", 1.35));
            if (hcol->size() < static_cast<std::size_t>(hf.width) * hf.height) {
                res.error = "scatter.points: height layer is smaller than the heightfield";
                return res;
            }

            // Points live at continuous positions, so the surface is sampled bilinearly there: taking the
            // floor cell instead leaves points floating above / sunk into the terrain by up to one cell of relief.
            const float du_cell = 1.0f / std::max(1.0f, static_cast<float>(hf.width - 1u));
            const float dv_cell = 1.0f / std::max(1.0f, static_cast<float>(hf.height - 1u));
            auto sample_uv = [&](float su, float sv) -> float {
                return sample_layer_bilinear(*hcol, hf.width, hf.height, su, sv);
            };

            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto scl = std::make_shared<std::vector<float>>();
            auto ids = std::make_shared<std::vector<uint32_t>>();
            pos->reserve(target);
            nrm->reserve(target);
            scl->reserve(target);
            ids->reserve(target);

            const float cell_x = hf.cell_size_x();
            const float cell_z = hf.cell_size_z();

            for (uint32_t i = 0; i < target; ++i) {
                const float u = hash_unit_f32(seed, i, 1u);
                const float v = hash_unit_f32(seed, i, 2u);
                const float h = sample_uv(u, v);
                if (h < min_h || h > max_h) continue;

                // Central difference over one cell each side; at the borders the span really covered shrinks.
                const float u0 = std::max(0.0f, u - du_cell), u1 = std::min(1.0f, u + du_cell);
                const float v0 = std::max(0.0f, v - dv_cell), v1 = std::min(1.0f, v + dv_cell);
                const float span_x = (u1 - u0) / du_cell * cell_x;
                const float span_z = (v1 - v0) / dv_cell * cell_z;
                const float dx = (sample_uv(u1, v) - sample_uv(u0, v)) / std::max(1e-4f, span_x);
                const float dz = (sample_uv(u, v1) - sample_uv(u, v0)) / std::max(1e-4f, span_z);
                const Vec3f n = normalize({-dx, 1.0f, -dz});
                if (n.y < min_up_y) continue;

                const float s = min_s + (max_s - min_s) * hash_unit_f32(seed, i, 3u);
                pos->push_back({u * hf.world_size_x, h, v * hf.world_size_z});
                nrm->push_back(n);
                scl->push_back(s);
                ids->push_back(i);
            }

            auto pc = std::make_shared<PointCloud>();
            pc->positions = pos;
            pc->normals = nrm;
            pc->pscale = scl;
            pc->ids = ids;
            pc->residency = BufferResidency::CpuOnly;

            res.output = inputs[0];
            res.output.points = std::move(pc);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 7. mesh.from_heightfield
    reg.register_op({
        "mesh.from_heightfield",
        "Mesh",
        "Converts a heightfield into an indexed, smooth-normal, UV-mapped PolyMesh ready for MeshShade GLB export.",
        1,
        1,
        {
            {"stride", "Grid Stride", "Subsampling stride (1=full res, 2=half, 4=quarter)", int64_t{2}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "mesh.from_heightfield requires a heightfield on input 0";
                return res;
            }
            const auto& hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            const uint32_t stride = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "stride", 2), 1, 32));
            res.output = inputs[0];
            res.output.mesh = io::heightfield_to_polymesh(hf, *hcol, stride);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 8. io.import_heightfield (Shaderixel .exr / .pfm with automatic hot-reload via file mtime!)
    reg.register_op({
        "io.import_heightfield",
        "IO",
        "Imports a 32-bit float heightfield/mask (.exr or .pfm from Shaderixel) with automatic hot-reload.",
        0,
        1,
        {
            {"path", "File Path", "Path to .exr or .pfm file", std::string{}},
            {"layer_name", "Layer Name", "Target layer name (default: height)", std::string("height")},
            {"world_size", "World Size (m)", "Physical span in meters", 1024.0},
            {"height_scale", "Height Scale", "Scale multiplier applied on load", 1.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const std::string path = param_str(node, "path");
            if (path.empty()) {
                res.error = "io.import_heightfield requires a non-empty 'path'";
                return res;
            }
            uint32_t w = 0, h = 0;
            std::vector<float> data;
            if (!io::read_heightfield_file(path, w, h, data, &res.error)) {
                return res;
            }
            const float hs = static_cast<float>(param_f64(node, "height_scale", 1.0));
            if (hs != 1.0f) {
                for (float& v : data) v *= hs;
            }
            auto hf = std::make_shared<Heightfield>();
            hf->width = w;
            hf->height = h;
            hf->world_size_x = static_cast<float>(param_f64(node, "world_size", 1024.0));
            hf->world_size_z = hf->world_size_x;
            hf->set_layer(param_str(node, "layer_name", "height"), std::move(data));
            res.output.heightfield = std::move(hf);
            res.output.metadata["imported_heightfield"] = path;
            res.ok = true;
            return res;
        },
        [](const NodeInstance& node) { return io::file_mtime_token(param_str(node, "path")); },
    });

    // 9. io.export_heightfield (Shaderixel .exr 32-bit float / .pfm)
    reg.register_op({
        "io.export_heightfield",
        "IO",
        "Exports a heightfield layer as lossless 32-bit float OpenEXR (.exr) or PFM (.pfm) for Shaderixel & Unreal.",
        1,
        1,
        {
            {"path", "Output Path", "Destination .exr or .pfm path", std::string("seedxel_height.exr")},
            {"layer_name", "Layer Name", "Layer to export (height, slope, flow, curvature)", std::string("height")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "io.export_heightfield requires a heightfield on input 0";
                return res;
            }
            const auto& hf = *inputs[0].heightfield;
            const std::string layer = param_str(node, "layer_name", "height");
            auto col = resolve_heightfield_cpu(hf, layer, ctx, &res.pcie_download_bytes, &res.error);
            if (!col) return res;

            const std::string path = param_str(node, "path", "seedxel_height.exr");
            std::string extension = path.size() >= 4 ? path.substr(path.size() - 4) : std::string{};
            for (char& c : extension) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
            const bool is_pfm = extension == ".pfm";
            const bool ok = is_pfm
                                ? write_pfm_f32(path, hf.width, hf.height, col->data(), &res.error)
                                : io::write_exr_f32(path, hf.width, hf.height, col->data(), &res.error);
            if (!ok) return res;

            res.output = inputs[0];
            res.output.metadata["exported_heightfield"] = path;
            res.written_files.push_back(path);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 10. io.import_mesh_glb (MeshShade .glb with automatic hot-reload!)
    reg.register_op({
        "io.import_mesh_glb",
        "IO",
        "Imports a binary glTF 2.0 (.glb) mesh from MeshShade with automatic hot-reload.",
        0,
        1,
        {
            {"path", "GLB Path", "Path to .glb file", std::string{}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const std::string path = param_str(node, "path");
            if (path.empty()) {
                res.error = "io.import_mesh_glb requires a non-empty 'path'";
                return res;
            }
            auto mesh = std::make_shared<PolyMesh>();
            if (!io::read_mesh_glb(path, *mesh, &res.error)) {
                return res;
            }
            res.output.mesh = std::move(mesh);
            res.output.metadata["imported_mesh_glb"] = path;
            res.ok = true;
            return res;
        },
        [](const NodeInstance& node) { return io::file_mtime_token(param_str(node, "path")); },
    });

    // 11. io.export_mesh_glb (MeshShade & Unreal GLB 2.0)
    reg.register_op({
        "io.export_mesh_glb",
        "IO",
        "Exports PolyMesh (or auto-triangulates Heightfield) to binary glTF 2.0 (.glb) for MeshShade & Unreal.",
        1,
        1,
        {
            {"path", "Output GLB Path", "Destination .glb path", std::string("seedxel_mesh.glb")},
            {"heightfield_stride", "HF Stride", "Stride if auto-triangulating a heightfield", int64_t{2}},
            {"include_instances", "Include Instances", "Also write the trees, kit pieces and other instances: one shared glTF mesh per prototype, one node per instance", false},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty()) {
                res.error = "io.export_mesh_glb requires an input";
                return res;
            }
            std::shared_ptr<const PolyMesh> mesh = inputs[0].mesh;
            if (!mesh && inputs[0].heightfield && !inputs[0].heightfield->empty()) {
                const auto& hf = *inputs[0].heightfield;
                auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
                if (!hcol) return res;
                const uint32_t stride = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "heightfield_stride", 2), 1, 32));
                mesh = io::heightfield_to_polymesh(hf, *hcol, stride);
            }
            const auto instances = param_bool(node, "include_instances", false) ? inputs[0].instances : nullptr;
            const bool with_instances = instances && !instances->empty();
            if (!with_instances && (!mesh || mesh->vertex_count() == 0)) {
                res.error = "No PolyMesh or Heightfield available to export as GLB";
                return res;
            }
            const std::string path = param_str(node, "path", "seedxel_mesh.glb");
            res.written_files.push_back(path);
            if (!(with_instances ? io::write_instanced_glb(path, mesh.get(), *instances, &res.error) : io::write_mesh_glb(path, *mesh, &res.error))) {
                return res;
            }
            res.output = inputs[0];
            res.output.mesh = std::move(mesh);
            res.output.metadata["exported_mesh_glb"] = path;
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 12. io.load_modular_kit (MeshShade modular packs .sxkit.json with hot-reload!)
    reg.register_op({
        "io.load_modular_kit",
        "IO",
        "Loads a modular asset kit manifest (.sxkit.json) and its MeshShade GLB pieces with automatic hot-reload.",
        0,
        1,
        {
            {"path", "Kit Manifest Path", "Path to .sxkit.json manifest", std::string{}},
            {"load_meshes", "Load GLB Meshes", "Immediately load piece GLB meshes", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const std::string path = param_str(node, "path");
            if (path.empty()) {
                res.error = "io.load_modular_kit requires a non-empty 'path'";
                return res;
            }
            auto kit = std::make_shared<ModularKit>();
            if (!io::load_modular_kit(path, *kit, param_bool(node, "load_meshes", true), &res.error)) {
                return res;
            }
            res.output.modular_kit = std::move(kit);
            res.output.metadata["loaded_modular_kit"] = path;
            res.ok = true;
            return res;
        },
        [](const NodeInstance& node) { return io::file_mtime_token(param_str(node, "path")); },
    });

    // 13. export.preview_png
    reg.register_op({
        "export.preview_png",
        "Export",
        "Renders a shaded/attribute preview (GPU Slang or CPU fallback) to PNG.",
        1,
        1,
        {
            {"path", "Output PNG Path", "Destination PNG file path", std::string("seedxel_preview.png")},
            {"viz_mode", "Viz Mode", "0=shaded, 1=height, 2=slope, 3=flow, 4=curvature", int64_t{0}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty()) {
                res.error = "export.preview_png requires an input";
                return res;
            }
            const uint32_t viz = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "viz_mode", 0), 0, 4));
            uint32_t w = 0, h = 0;
            std::vector<uint8_t> rgba;
            if (!render_geometry_preview_rgba8(inputs[0], ctx, w, h, rgba, &res.used_gpu, &res.gpu_ms, &res.error, viz)) {
                return res;
            }
            const std::string out_path = param_str(node, "path", "seedxel_preview.png");
            if (!write_png_rgba8(out_path, w, h, rgba.data(), &res.error)) {
                return res;
            }
            res.output = inputs[0];
            res.output.metadata["last_preview_png"] = out_path;
            res.written_files.push_back(out_path);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 14. python.wrangle (Embedded Python scripting operator inside any .sxg graph!)
    reg.register_op({
        "python.wrangle",
        "Compute",
        "Executes custom Python code directly inside the Seedxel DAG with read/write access to heightfield heights (float32 array), metadata, and node parameters.",
        1,
        1,
        {
            {"code", "Python Code", "Python script body (variables: heights, width, height, world_size_x, world_size_z, param0, param1, metadata, math)",
             std::string(
                 "# Example: carve a smooth circular crater or plateau with param0/param1\n"
                 "cx, cy = width * 0.5, height * 0.5\n"
                 "rad = max(4.0, width * 0.18)\n"
                 "for y in range(height):\n"
                 "    dy = y - cy\n"
                 "    row = y * width\n"
                 "    for x in range(width):\n"
                 "        dx = x - cx\n"
                 "        d = math.hypot(dx, dy) / rad\n"
                 "        if d < 1.0:\n"
                 "            t = 0.5 * (1.0 + math.cos(d * math.pi))\n"
                 "            heights[row + x] = heights[row + x] * param0 + param1 * t\n"
                 "metadata['python_wrangle'] = 'ok'\n")},
            {"param0", "Param 0", "Float parameter passed to Python as param0", 1.0},
            {"param1", "Param 1", "Float parameter passed to Python as param1", 15.0},
            {"timeout_s", "Timeout (s)", "The script is stopped after this time (1..3600)", 120.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "python.wrangle requires a heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto in_h = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!in_h) return res;

            const std::string code = param_str(node, "code");
            const double p0 = param_f64(node, "param0", 1.0);
            const double p1 = param_f64(node, "param1", 0.0);

            const sx::TemporaryDirectory temporary("seedxel_pyw");
            const auto& work_dir = temporary.path();

            const auto h_bin = work_dir / "heights.f32";
            const auto meta_in = work_dir / "meta_in.json";
            const auto meta_out = work_dir / "meta_out.json";
            const auto user_py = work_dir / "user_code.py";
            const auto runner_py = work_dir / "runner.py";

            {
                std::ofstream f(h_bin, std::ios::binary);
                f.write(reinterpret_cast<const char*>(in_h->data()),
                        static_cast<std::streamsize>(in_h->size() * sizeof(float)));
            }
            {
                nlohmann::json mj{
                    {"width", in_hf.width},
                    {"height", in_hf.height},
                    {"world_size_x", in_hf.world_size_x},
                    {"world_size_z", in_hf.world_size_z},
                    {"param0", p0},
                    {"param1", p1},
                    {"metadata", inputs[0].metadata},
                };
                std::ofstream(meta_in) << mj.dump();
            }
            {
                std::ofstream(user_py) << code << "\n";
            }
            {
                std::ofstream r(runner_py);
                r << "import array, json, math, os, sys\n"
                  << "wdir = sys.argv[1]\n"
                  << "with open(os.path.join(wdir, 'meta_in.json'), 'r', encoding='utf-8') as f:\n"
                  << "    m = json.load(f)\n"
                  << "heights = array.array('f')\n"
                  << "with open(os.path.join(wdir, 'heights.f32'), 'rb') as f:\n"
                  << "    heights.frombytes(f.read())\n"
                  << "ns = {\n"
                  << "    'math': math,\n"
                  << "    'heights': heights,\n"
                  << "    'width': int(m['width']),\n"
                  << "    'height': int(m['height']),\n"
                  << "    'world_size_x': float(m['world_size_x']),\n"
                  << "    'world_size_z': float(m['world_size_z']),\n"
                  << "    'param0': float(m['param0']),\n"
                  << "    'param1': float(m['param1']),\n"
                  << "    'metadata': dict(m.get('metadata', {})),\n"
                  << "}\n"
                  << "with open(os.path.join(wdir, 'user_code.py'), 'r', encoding='utf-8') as f:\n"
                  << "    src = f.read()\n"
                  << "exec(compile(src, 'python.wrangle', 'exec'), ns)\n"
                  << "out_h = ns['heights']\n"
                  << "if not isinstance(out_h, array.array) or out_h.typecode != 'f':\n"
                  << "    out_h = array.array('f', [float(v) for v in out_h])\n"
                  << "with open(os.path.join(wdir, 'heights.f32'), 'wb') as f:\n"
                  << "    f.write(out_h.tobytes())\n"
                  << "clean_meta = {str(k): str(v) for k, v in ns['metadata'].items()}\n"
                  << "with open(os.path.join(wdir, 'meta_out.json'), 'w', encoding='utf-8') as f:\n"
                  << "    json.dump(clean_meta, f)\n";
            }

#ifdef _WIN32
            std::string py_exe = "python";
#else
            std::string py_exe = "python3";
#endif
#ifdef SEEDXEL_PYTHON_EXE
            // Only the developer build should use the build machine's interpreter.
            if (!std::filesystem::exists(sx::runtime_root() / "_cyinstall"))
                py_exe = SEEDXEL_PYTHON_EXE;
#endif
            const double timeout_s = std::clamp(param_f64(node, "timeout_s", 120.0), 1.0, 3600.0);
            const auto run = sx::run_process(py_exe, {"-X", "utf8", sx::path_to_utf8(runner_py), sx::path_to_utf8(work_dir)},
                                             std::chrono::milliseconds(static_cast<int64_t>(timeout_s * 1000.0)));
            if (!run.ok()) {
                res.error = !run.started ? "python.wrangle: " + run.error
                    : run.timed_out ? "python.wrangle stopped after timeout_s = " + std::to_string(timeout_s) + " s: " + run.output
                                    : "python.wrangle execution failed (exit " + std::to_string(run.exit_code) + "): " + run.output;
                return res;
            }

            std::vector<float> out_h(in_h->size(), 0.0f);
            {
                std::error_code size_error;
                const auto bytes = std::filesystem::file_size(h_bin, size_error);
                if (size_error || bytes != out_h.size() * sizeof(float)) {
                    res.error = "python.wrangle: the script must leave width * height = " + std::to_string(out_h.size()) +
                                " values in heights" +
                                (size_error ? std::string{} : ", not " + std::to_string(bytes / sizeof(float)));
                    return res;
                }
                std::ifstream hf_in(h_bin, std::ios::binary);
                hf_in.read(reinterpret_cast<char*>(out_h.data()),
                           static_cast<std::streamsize>(out_h.size() * sizeof(float)));
                if (!hf_in) {
                    res.error = "python.wrangle: the heights written by the script cannot be read";
                    return res;
                }
            }

            res.output = inputs[0];
            auto hf = std::make_shared<Heightfield>(in_hf);
            hf->set_layer("height", std::move(out_h));
            res.output.heightfield = std::move(hf);

            if (std::ifstream mf(meta_out); mf) {
                try {
                    nlohmann::json mj;
                    mf >> mj;
                    if (mj.is_object()) {
                        for (const auto& [k, v] : mj.items()) {
                            res.output.metadata[k] = v.is_string() ? v.get<std::string>() : v.dump();
                        }
                    }
                } catch (...) {}
            }
            if (!run.output.empty()) res.output.metadata["python_stdout"] = run.output;
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 15. io.import_mesh (Universal .glb, .obj, .fbx via ufbx, .usda, .blend auto-converted!)
    reg.register_op({
        "io.import_mesh",
        "IO",
        "Imports any 3D mesh (.glb, .obj, .fbx via ufbx, .usda, or .blend via Blender CLI cache) with automatic hot-reload.",
        0,
        1,
        {
            {"path", "Mesh File Path", "Path to .glb, .obj, .fbx, .usda, or .blend file", std::string{}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const std::string path = param_str(node, "path");
            if (path.empty()) {
                res.error = "io.import_mesh requires a non-empty 'path'";
                return res;
            }
            auto mesh = std::make_shared<PolyMesh>();
            if (!io::read_mesh_universal(path, *mesh, &res.error)) return res;
            res.output.mesh = std::move(mesh);
            res.output.metadata["imported_mesh"] = path;
            res.ok = true;
            return res;
        },
        [](const NodeInstance& node) { return io::file_mtime_token(param_str(node, "path")); },
    });

    // 16. io.export_mesh (Universal .glb, .obj, .usda exporter!)
    reg.register_op({
        "io.export_mesh",
        "Export",
        "Exports a PolyMesh (or heightfield mesh) to .glb, .obj, or .usda (OpenUSD ASCII).",
        1,
        1,
        {
            {"path", "Output Path (.glb/.obj/.usda)", "Destination 3D mesh file", std::string("seedxel_mesh.obj")},
            {"stride", "Heightfield Stride", "Triangulation stride when exporting a heightfield", int64_t{2}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty()) {
                res.error = "io.export_mesh requires an input";
                return res;
            }
            std::shared_ptr<const PolyMesh> mesh = inputs[0].mesh;
            if (!mesh && inputs[0].heightfield && !inputs[0].heightfield->empty()) {
                auto hcol = resolve_heightfield_cpu(*inputs[0].heightfield, "height", ctx, &res.pcie_download_bytes, &res.error);
                if (!hcol) return res;
                const uint32_t stride = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "stride", 2), 1, 16));
                mesh = io::heightfield_to_polymesh(*inputs[0].heightfield, *hcol, stride);
            }
            if (!mesh) {
                res.error = "io.export_mesh requires a PolyMesh or Heightfield";
                return res;
            }
            const std::string path = param_str(node, "path", "seedxel_mesh.obj");
            if (!io::write_mesh_universal(path, *mesh, &res.error)) return res;
            res.written_files.push_back(path);
            res.output = inputs[0];
            res.output.mesh = std::move(mesh);
            res.output.metadata["exported_mesh"] = path;
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 17. io.inspect_uasset (Native Unreal .uasset/.uobject header metadata & SoftObjectPath inspector)
    reg.register_op({
        "io.inspect_uasset",
        "IO",
        "Inspects an Unreal Engine .uasset/.uobject binary header natively and extracts its /Game/... SoftObjectPath for zero-copy SeedxelUE instancing.",
        0,
        1,
        {
            {"path", "Unreal Asset Path (.uasset/.uobject)", "Path to .uasset or .uobject file", std::string{}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const std::string path = param_str(node, "path");
            if (path.empty()) {
                res.error = "io.inspect_uasset requires a non-empty 'path'";
                return res;
            }
            io::UAssetHeaderInfo info;
            if (!io::inspect_uasset_header(path, info, &res.error)) return res;
            res.output.metadata["uasset_valid"] = info.valid_ue_package ? "true" : "false";
            res.output.metadata["uasset_is_ue5"] = info.is_ue5 ? "true" : "false";
            res.output.metadata["uasset_ue5_version"] = std::to_string(info.file_version_ue5);
            res.output.metadata["uasset_soft_object_path"] = info.soft_object_path;
            res.output.metadata["uasset_folder"] = info.folder_name;
            res.output.metadata["uasset_name_count"] = std::to_string(info.name_count);
            res.ok = true;
            return res;
        },
        [](const NodeInstance& node) { return io::file_mtime_token(param_str(node, "path")); },
    });

    // 18. override.paint_mask (Non-destructive artist brush strokes preserved across upstream recooks!)
    reg.register_op({
        "override.paint_mask",
        "Override",
        "Applies non-destructive artist paint/sculpt strokes (stored as strokes_json) onto artist_mask and height, surviving any upstream seed or erosion recook.",
        1,
        1,
        {
            {"layer_name", "Target Mask Layer", "Mask layer written (e.g. artist_mask, road_mask, water_mask)", std::string("artist_mask")},
            {"strokes_json", "Brush Strokes JSON", "JSON array of {u, v, radius, value, height_delta}", std::string("[]")},
            {"height_scale", "Sculpt Strength", "Global multiplier on height_delta sculpting", 1.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "override.paint_mask requires a Heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            const std::string layer_name = param_str(node, "layer_name", "artist_mask");
            const float h_scale = static_cast<float>(param_f64(node, "height_scale", 1.0));
            const std::string sjson = param_str(node, "strokes_json", "[]");

            nlohmann::json strokes = nlohmann::json::array();
            try {
                strokes = nlohmann::json::parse(sjson);
            } catch (const std::exception& e) {
                res.error = std::string("Invalid strokes_json: ") + e.what();
                return res;
            }

            const uint32_t W = in_hf.width, H = in_hf.height;
            if (W < 2u || H < 2u || hcol->size() != static_cast<std::size_t>(W) * H) {
                res.error = "override.paint_mask: heightfield is too small or its height layer has the wrong size";
                return res;
            }
            if (layer_name.empty() || layer_name == "height") {
                res.error = "override.paint_mask: layer_name must name a mask layer (not empty, not 'height')";
                return res;
            }
            std::vector<float> heights = *hcol;
            std::vector<float> mask = copy_layer_or_zero(in_hf, layer_name, ctx, &res.pcie_download_bytes);

            std::size_t applied = 0;
            if (strokes.is_array()) {
                for (const auto& st : strokes) {
                    if (!st.is_object()) continue;
                    const float u = std::clamp(json_number_or(st, "u", 0.5f), 0.0f, 1.0f);
                    const float v = std::clamp(json_number_or(st, "v", 0.5f), 0.0f, 1.0f);
                    const float rad = std::clamp(json_number_or(st, "radius", 0.08f), 0.005f, 0.5f);
                    const float val = std::clamp(json_number_or(st, "value", 1.0f), 0.0f, 1.0f);
                    const float hd = json_number_or(st, "height_delta", 0.0f) * h_scale;

                    const int32_t cx = static_cast<int32_t>(u * static_cast<float>(W - 1u));
                    const int32_t cy = static_cast<int32_t>(v * static_cast<float>(H - 1u));
                    const int32_t rx = std::max(1, static_cast<int32_t>(std::ceil(rad * static_cast<float>(W))));
                    const int32_t ry = std::max(1, static_cast<int32_t>(std::ceil(rad * static_cast<float>(H))));
                    for (int32_t y = std::max(0, cy - ry); y <= std::min(static_cast<int32_t>(H) - 1, cy + ry); ++y) {
                        for (int32_t x = std::max(0, cx - rx); x <= std::min(static_cast<int32_t>(W) - 1, cx + rx); ++x) {
                            const float du = (static_cast<float>(x) / static_cast<float>(W - 1u)) - u;
                            const float dv = (static_cast<float>(y) / static_cast<float>(H - 1u)) - v;
                            const float d = std::sqrt(du * du + dv * dv) / rad;
                            if (d >= 1.0f) continue;
                            const float t = 1.0f - d;
                            const float falloff = t * t * (3.0f - 2.0f * t);
                            const std::size_t idx = static_cast<std::size_t>(y) * W + static_cast<std::size_t>(x);
                            mask[idx] = std::clamp(mask[idx] * (1.0f - falloff) + val * falloff, 0.0f, 1.0f);
                            heights[idx] += hd * falloff;
                        }
                    }
                    ++applied;
                }
            }

            auto out_hf = std::make_shared<Heightfield>(in_hf);
            out_hf->set_layer("height", std::move(heights));
            out_hf->set_layer(layer_name, std::move(mask));
            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.metadata["override_strokes_applied"] = std::to_string(applied);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 19. override.spline_edit (Non-destructive user-drawn spline overlay for custom roads/rivers/walls!)
    reg.register_op({
        "override.spline_edit",
        "Override",
        "Appends a non-destructive artist-authored 2D/3D spline (points_json) to the CurveNetwork and optionally stamps it into road_mask or water_mask.",
        1,
        1,
        {
            {"points_json", "Control Points JSON", "JSON array of [u, v] normalized (0..1) terrain coordinates", std::string("[[0.15,0.5],[0.45,0.42],[0.85,0.62]]")},
            {"width_m", "Spline Width (m)", "Corridor width stamped onto target mask", 12.0},
            {"stamp_layer", "Stamp Layer", "Optional mask layer to paint (road_mask, water_mask, artist_mask, or empty)", std::string("road_mask")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "override.spline_edit requires a Heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            nlohmann::json jpts;
            try {
                jpts = nlohmann::json::parse(param_str(node, "points_json", "[]"));
            } catch (const std::exception& e) {
                res.error = std::string("Invalid points_json: ") + e.what();
                return res;
            }
            if (!jpts.is_array() || jpts.size() < 2) {
                res.error = "override.spline_edit requires at least 2 [u,v] control points";
                return res;
            }

            const float width_m = static_cast<float>(std::clamp(param_f64(node, "width_m", 12.0), 1.0, 100.0));
            const std::string stamp_layer = param_str(node, "stamp_layer", "road_mask");
            const uint32_t W = in_hf.width, H = in_hf.height;
            if (W < 2u || H < 2u || hcol->size() != static_cast<std::size_t>(W) * H) {
                res.error = "override.spline_edit: heightfield is too small or its height layer has the wrong size";
                return res;
            }
            if (stamp_layer == "height") {
                res.error = "override.spline_edit: stamp_layer must be a mask layer, not 'height'";
                return res;
            }

            // Keep only well-formed, finite [u, v] pairs. The count is re-checked afterwards: an array such
            // as [0.1, 0.5] passes the size test above but contains no control point at all.
            std::vector<Vec2f> ctrl;
            for (const auto& pt : jpts) {
                if (!pt.is_array() || pt.size() < 2 || !pt[0].is_number() || !pt[1].is_number()) continue;
                const float cu = pt[0].get<float>();
                const float cv = pt[1].get<float>();
                if (!std::isfinite(cu) || !std::isfinite(cv)) continue;
                ctrl.push_back({std::clamp(cu, 0.0f, 1.0f), std::clamp(cv, 0.0f, 1.0f)});
            }
            if (ctrl.size() < 2) {
                res.error = "override.spline_edit requires at least 2 valid [u, v] control points (got " +
                            std::to_string(ctrl.size()) + " usable out of " + std::to_string(jpts.size()) + " entries)";
                return res;
            }
            constexpr std::size_t kMaxControlPoints = 4096;
            if (ctrl.size() > kMaxControlPoints) {
                res.error = "override.spline_edit accepts at most " + std::to_string(kMaxControlPoints) + " control points";
                return res;
            }

            auto curves = inputs[0].curves ? std::make_shared<CurveNetwork>(*inputs[0].curves)
                                           : std::make_shared<CurveNetwork>();
            CurveEdge ce;
            ce.id = static_cast<uint32_t>(curves->edges.size());
            ce.width = width_m;

            std::vector<float> mask;
            if (!stamp_layer.empty()) {
                mask = copy_layer_or_zero(in_hf, stamp_layer, ctx, &res.pcie_download_bytes);
            }

            // A corridor thinner than a cell still marks one cell on each side of its axis.
            const float cell_x = std::max(1e-4f, in_hf.cell_size_x());
            const float cell_z = std::max(1e-4f, in_hf.cell_size_z());
            const float stamp_r = std::max(width_m * 0.5f, std::max(cell_x, cell_z));
            for (std::size_t s = 0; s + 1 < ctrl.size(); ++s) {
                if (!mask.empty()) {
                    const auto metres = [&](const Vec2f& c) { return Vec2f{c.x * in_hf.world_size_x, c.y * in_hf.world_size_z}; };
                    stamp_segment(mask, W, H, cell_x, cell_z, metres(ctrl[s]), metres(ctrl[s + 1]), stamp_r);
                }
                constexpr int kSub = 24;
                // Interior control points are shared by two segments: emit them once.
                for (int k = (s == 0 ? 0 : 1); k <= kSub; ++k) {
                    const float t = static_cast<float>(k) / static_cast<float>(kSub);
                    const float u = ctrl[s].x + (ctrl[s + 1].x - ctrl[s].x) * t;
                    const float v = ctrl[s].y + (ctrl[s + 1].y - ctrl[s].y) * t;
                    const float wy = sample_layer_bilinear(*hcol, W, H, u, v);
                    ce.samples.push_back({u * in_hf.world_size_x, wy, v * in_hf.world_size_z});
                }
            }
            if (ce.samples.size() < 2) {
                res.error = "override.spline_edit produced no samples";
                return res;
            }
            const uint32_t n0 = static_cast<uint32_t>(curves->nodes.size());
            const uint32_t edge_index = static_cast<uint32_t>(curves->edges.size());
            CurveNode node_a;
            node_a.id = n0;
            node_a.position = ce.samples.front();
            node_a.incident_edges.push_back(edge_index);
            CurveNode node_b;
            node_b.id = n0 + 1u;
            node_b.position = ce.samples.back();
            node_b.incident_edges.push_back(edge_index);
            curves->nodes.push_back(std::move(node_a));
            curves->nodes.push_back(std::move(node_b));
            ce.start_node = n0;
            ce.end_node = n0 + 1;
            curves->edges.push_back(std::move(ce));

            res.output = inputs[0];
            if (!mask.empty()) {
                auto out_hf = std::make_shared<Heightfield>(in_hf);
                out_hf->set_layer(stamp_layer, std::move(mask));
                res.output.heightfield = std::move(out_hf);
            }
            res.output.curves = std::move(curves);
            res.output.metadata["override_spline_points"] = std::to_string(ctrl.size());
            res.ok = true;
            return res;
        },
        nullptr,
    });

    return reg;
}

} // namespace sx::graph
