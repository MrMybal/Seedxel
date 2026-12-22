#include "sx/ops/world_ops.hpp"
#include "sx/core/city.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/parallel.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace sx::ops {

namespace {

using world_detail::bilinear_grid;
using world_detail::clamp_index;
using world_detail::json_f32;
using world_detail::json_str;
using world_detail::optional_layer;
using world_detail::param_f32;
using world_detail::param_seed;
using world_detail::required_height;
using world_detail::safe_cell;

constexpr float kTwoPi = 6.28318530718f;
constexpr std::size_t kRowGrain = 64; // Heightfield rows per parallel chunk

// Distance (metres, XZ plane) from a point to segment AB; out_t is the clamped parameter of the closest point.
float river_segment_distance(float px, float pz, float ax, float az, float bx, float bz, float& out_t) {
    const float vx = bx - ax;
    const float vz = bz - az;
    const float len2 = vx * vx + vz * vz;
    float t = 0.0f;
    if (len2 > 1e-12f) {
        t = std::clamp(((px - ax) * vx + (pz - az) * vz) / len2, 0.0f, 1.0f);
    }
    out_t = t;
    const float dx = px - (ax + vx * t);
    const float dz = pz - (az + vz * t);
    return std::sqrt(dx * dx + dz * dz);
}

// Central difference with the true sample span, so border cells (one-sided stencil) are not under-estimated by 2x.
// i0 <= i1 are the clamped neighbour indices, 'cell' the grid spacing in metres.
float span_gradient(float v0, float v1, uint32_t i0, uint32_t i1, float cell) {
    return (i1 > i0) ? (v1 - v0) / (static_cast<float>(i1 - i0) * cell) : 0.0f;
}

enum class ZoneBrushKind : uint8_t { Green, Urban, Water, Raise, Lower, Density, Erase };

struct ZoneBrush {
    const char* name;
    ZoneBrushKind kind;
    int zone_value;   // 'zone_paint' value (BuildingZone + 1), 0 = leaves it alone
    float urban_peak; // Highest 'urban_mask' the brush paints, the same as the city generator stamps
};

constexpr int zone_paint_value(BuildingZone z) { return static_cast<int>(z) + 1; }

constexpr ZoneBrush kZoneBrushes[] = {
    {"Downtown", ZoneBrushKind::Urban, zone_paint_value(BuildingZone::Downtown), 1.0f},
    {"Commercial", ZoneBrushKind::Urban, zone_paint_value(BuildingZone::Commercial), 0.72f},
    {"Residential", ZoneBrushKind::Urban, zone_paint_value(BuildingZone::Residential), 0.72f},
    {"Industrial", ZoneBrushKind::Urban, zone_paint_value(BuildingZone::Industrial), 0.72f},
    {"Park", ZoneBrushKind::Green, zone_paint_value(BuildingZone::Park), 0.0f},
    {"Historic", ZoneBrushKind::Urban, zone_paint_value(BuildingZone::Historic), 1.0f},
    {"Forest", ZoneBrushKind::Green, zone_paint_value(BuildingZone::Park), 0.0f},
    {"Water", ZoneBrushKind::Water, 0, 0.0f},
    {"Raise", ZoneBrushKind::Raise, 0, 0.0f},
    {"Lower", ZoneBrushKind::Lower, 0, 0.0f},
    {"Density", ZoneBrushKind::Density, 0, 0.0f},
    {"Erase", ZoneBrushKind::Erase, 0, 0.0f},
};

const ZoneBrush* find_zone_brush(const std::string& name) {
    const auto lower = [](char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; };
    for (const ZoneBrush& b : kZoneBrushes) {
        const std::string known = b.name;
        if (std::equal(known.begin(), known.end(), name.begin(), name.end(), [&](char x, char y) { return lower(x) == lower(y); })) return &b;
    }
    return nullptr;
}

std::string zone_brush_names() {
    std::string out;
    for (const ZoneBrush& b : kZoneBrushes) out += (out.empty() ? "" : ", ") + std::string(b.name);
    return out;
}

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

void append_branch_segment(std::vector<Vec3f>& pos,
                           std::vector<Vec3f>& nrm,
                           std::vector<Vec2f>& uv,
                           std::vector<uint32_t>& idx,
                           const Vec3f& a,
                           const Vec3f& b,
                           float r0,
                           float r1,
                           uint32_t sides) {
    const Vec3f dir = normalize(b - a);
    const Vec3f ref = (std::abs(dir.y) < 0.9f) ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0};
    const Vec3f right = normalize(cross3(dir, ref));
    const Vec3f fwd = normalize(cross3(right, dir));
    const uint32_t base = static_cast<uint32_t>(pos.size());
    for (uint32_t k = 0; k < sides; ++k) {
        const float ang = static_cast<float>(k) * kTwoPi / static_cast<float>(sides);
        const Vec3f rad = right * std::cos(ang) + fwd * std::sin(ang);
        pos.push_back(a + rad * r0); nrm.push_back(rad); uv.push_back({static_cast<float>(k) / sides, 0.0f});
        pos.push_back(b + rad * r1); nrm.push_back(rad); uv.push_back({static_cast<float>(k) / sides, 1.0f});
    }
    for (uint32_t k = 0; k < sides; ++k) {
        const uint32_t kn = (k + 1) % sides;
        const uint32_t i0 = base + k * 2, i1 = base + kn * 2;
        idx.push_back(i0); idx.push_back(i0 + 1); idx.push_back(i1 + 1);
        idx.push_back(i0); idx.push_back(i1 + 1); idx.push_back(i1);
    }
}

void append_leaf_cluster(std::vector<Vec3f>& pos,
                         std::vector<Vec3f>& nrm,
                         std::vector<Vec2f>& uv,
                         std::vector<uint32_t>& idx,
                         const Vec3f& c,
                         float r) {
    // Low-poly octahedron foliage tuft
    const Vec3f verts[6] = {
        {c.x, c.y + r, c.z}, {c.x, c.y - r * 0.7f, c.z},
        {c.x + r, c.y, c.z}, {c.x - r, c.y, c.z},
        {c.x, c.y, c.z + r}, {c.x, c.y, c.z - r},
    };
    const uint32_t faces[8][3] = {
        {0, 4, 2}, {0, 2, 5}, {0, 5, 3}, {0, 3, 4},
        {1, 2, 4}, {1, 5, 2}, {1, 3, 5}, {1, 4, 3},
    };
    for (const auto& f : faces) {
        const Vec3f& a = verts[f[0]], &b = verts[f[1]], &d = verts[f[2]];
        const Vec3f fn = normalize(cross3(b - a, d - a));
        const uint32_t base = static_cast<uint32_t>(pos.size());
        pos.push_back(a); pos.push_back(b); pos.push_back(d);
        nrm.push_back(fn); nrm.push_back(fn); nrm.push_back(fn);
        uv.push_back({0, 0}); uv.push_back({1, 0}); uv.push_back({0.5f, 1});
        idx.push_back(base); idx.push_back(base + 1); idx.push_back(base + 2);
    }
}

} // namespace

void register_hydrology_and_biome_operators(graph::OperatorRegistry& reg) {
    using namespace graph;

    // 1. water.hydrology_rivers_lakes (Meandering Rivers + Carved Beds + Flooded Lakes + Moisture Mask!)
    //
    // Every routing decision reads the UNCARVED input heights; the carved terrain is only ever written. (Reading
    // the working copy back made each river follow, and keep deepening, its own trench.)
    //   1. Drainage: a priority-flood over a world-space routing lattice (512 nodes along the longer side, whatever
    //      the grid resolution) gives every node a receiver
    //      whose depression-filled elevation is not higher, so a river always reaches the lake level or the border.
    //   2. Centreline: the receiver chain is smoothed, resampled by arc length and given a gentle seeded meander.
    //   3. Profile: a monotone water-surface profile is derived from the input heights along that centreline.
    //   4. Carve: each cell takes min(current, blend(input height, bed)) by its distance to the centreline, which
    //      is idempotent (overlapping segments / rivers do not compound) and works in metres (non-square cells OK).
    reg.register_op({
        "water.hydrology_rivers_lakes",
        "Hydrology",
        "Routes meandering rivers down the depression-filled drainage of the terrain, carves riverbeds/banks, floods lowland lakes, and outputs water_mask, water_depth, and moisture layers.",
        1,
        1,
        {
            {"river_count", "River Count", "Number of rivers starting from highland springs", int64_t{2}},
            {"river_width_m", "River Width (m)", "Nominal channel width in meters", 14.0},
            {"carve_depth_m", "Channel Carve Depth (m)", "Depth carved below surrounding terrain", 5.5},
            {"lake_level_ratio", "Lake Level Ratio (0..0.5)", "Normalized elevation below which basins flood into lakes", 0.18},
            {"seed", "Seed", "Hydrology seed", int64_t{4242}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "water.hydrology_rivers_lakes requires a Heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = required_height(in_hf, ctx, res);
            if (!hcol) return res;

            const uint32_t W = in_hf.width;
            const uint32_t H = in_hf.height;
            const std::size_t N = static_cast<std::size_t>(W) * H;
            const uint32_t n_rivers = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "river_count", 2), 1, 16));
            const float width_m = param_f32(node, "river_width_m", 14.0, 2.0, 80.0);
            const float carve_d = param_f32(node, "carve_depth_m", 5.5, 0.5, 40.0);
            const float lake_ratio = param_f32(node, "lake_level_ratio", 0.18, 0.0, 0.55);
            const uint32_t seed = param_seed(node, "seed", 4242);

            const std::vector<float>& src = *hcol; // Uncarved input: routing, profile and carve targets read this
            std::vector<float> heights = src;      // Working copy: write-only for the river pass
            std::vector<float> water_mask(N, 0.0f);
            std::vector<float> water_depth(N, 0.0f);
            std::vector<float> moisture(N, 0.15f);

            float min_h = std::numeric_limits<float>::infinity();
            float max_h = -std::numeric_limits<float>::infinity();
            for (const float v : src) {
                if (!std::isfinite(v)) continue;
                if (v < min_h) min_h = v;
                if (v > max_h) max_h = v;
            }
            if (!(min_h <= max_h)) {
                min_h = 0.0f;
                max_h = 0.0f;
            }
            const float lake_level = min_h + (max_h - min_h) * lake_ratio;

            const float cell_x = safe_cell(in_hf.cell_size_x());
            const float cell_z = safe_cell(in_hf.cell_size_z());
            const float min_cell = std::min(cell_x, cell_z);
            const float max_cell = std::max(cell_x, cell_z);
            const float extent_x = static_cast<float>(W - 1u) * cell_x;
            const float extent_z = static_cast<float>(H - 1u) * cell_z;
            const int32_t last_x = static_cast<int32_t>(W) - 1;
            const int32_t last_z = static_cast<int32_t>(H) - 1;
            // Channel half-width in metres (never thinner than two cells) and the moisture halo around it.
            const float rad_m = std::max(width_m * 0.5f, 2.0f * max_cell);
            const float halo_m = rad_m * 3.0f;

            auto sample_src = [&](float wx, float wz) -> float {
                return bilinear_grid(src, W, H, wx / cell_x, wz / cell_z);
            };

            // --- 1. Drainage routing lattice ---
            // The lattice lives in WORLD space: a fixed number of nodes along the longer side, at fixed world
            // positions, each holding the box-filtered input height around it. The same terrain sampled at 256^2 or
            // 2048^2 therefore gives (almost) the same routing surface, hence the same springs, the same paths and
            // the same river lengths. (Springs picked from full-resolution cells with a margin in cells, and a lattice
            // whose pitch and filtering followed the grid, made every resolution trace different rivers.)
            // Grids under 128 cells get a proportionally smaller lattice (4 nodes per cell at most).
            constexpr uint32_t kRouteNodes = 512u;
            const float max_extent = std::max(extent_x, extent_z);
            const uint32_t n_long = std::min(kRouteNodes, 4u * std::max(W, H));
            const float pitch = (max_extent > 0.0f) ? max_extent / static_cast<float>(n_long) : 1.0f;
            auto lattice_count = [&](float extent) -> uint32_t {
                if (!(extent > 0.0f)) return 1u;
                return static_cast<uint32_t>(std::clamp(std::ceil(extent / pitch - 1.0e-3f), 1.0f, static_cast<float>(n_long)));
            };
            const uint32_t RW = lattice_count(extent_x);
            const uint32_t RH = lattice_count(extent_z);
            const std::size_t RN = static_cast<std::size_t>(RW) * RH;
            const float pitch_x = extent_x / static_cast<float>(RW);
            const float pitch_z = extent_z / static_cast<float>(RH);

            // Node (rx, ry) covers the world box [rx, rx + 1) * pitch_x by [ry, ry + 1) * pitch_z. Its height is the
            // mean of bilinear samples spaced about one grid cell apart inside that box (a single centre sample when
            // the grid is coarser than the lattice).
            const uint32_t sub_x = static_cast<uint32_t>(std::clamp(std::ceil(pitch_x / cell_x), 1.0f, 16.0f));
            const uint32_t sub_z = static_cast<uint32_t>(std::clamp(std::ceil(pitch_z / cell_z), 1.0f, 16.0f));
            std::vector<float> route_h(RN, max_h);
            parallel_for(0, RH, 16, [&](std::size_t row_begin, std::size_t row_end) {
            for (uint32_t ry = static_cast<uint32_t>(row_begin); ry < row_end; ++ry) {
                for (uint32_t rx = 0; rx < RW; ++rx) {
                    double sum = 0.0;
                    uint32_t count = 0;
                    for (uint32_t b = 0; b < sub_z; ++b) {
                        const float wz = (static_cast<float>(ry) + (static_cast<float>(b) + 0.5f) / static_cast<float>(sub_z)) * pitch_z;
                        for (uint32_t a = 0; a < sub_x; ++a) {
                            const float wx = (static_cast<float>(rx) + (static_cast<float>(a) + 0.5f) / static_cast<float>(sub_x)) * pitch_x;
                            const float v = sample_src(wx, wz);
                            if (std::isfinite(v)) {
                                sum += static_cast<double>(v);
                                ++count;
                            }
                        }
                    }
                    if (count > 0u) {
                        route_h[static_cast<std::size_t>(ry) * RW + rx] = static_cast<float>(sum / static_cast<double>(count));
                    }
                }
            }
            });

            // Priority-flood (lowest first, FIFO among equal heights so flats are crossed along near-shortest paths).
            // The (height, insertion order) key is a strict total order, so the result is fully deterministic.
            struct FloodEntry {
                float h;
                uint32_t order;
                uint32_t cell;
            };
            struct FloodLater {
                bool operator()(const FloodEntry& a, const FloodEntry& b) const {
                    if (a.h != b.h) return a.h > b.h;
                    return a.order > b.order;
                }
            };
            std::priority_queue<FloodEntry, std::vector<FloodEntry>, FloodLater> frontier;
            std::vector<float> filled = route_h;
            std::vector<uint32_t> recv(RN, UINT32_MAX);
            std::vector<uint8_t> closed(RN, 0u);
            uint32_t flood_order = 0;
            auto seed_outlet = [&](uint32_t rx, uint32_t ry) {
                const uint32_t c = ry * RW + rx;
                if (closed[c] != 0u) return;
                closed[c] = 1u;
                recv[c] = c; // World-border cells drain off the map
                frontier.push({route_h[c], flood_order++, c});
            };
            for (uint32_t rx = 0; rx < RW; ++rx) {
                seed_outlet(rx, 0u);
                seed_outlet(rx, RH - 1u);
            }
            for (uint32_t ry = 0; ry < RH; ++ry) {
                seed_outlet(0u, ry);
                seed_outlet(RW - 1u, ry);
            }
            constexpr int kNbX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
            constexpr int kNbY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
            while (!frontier.empty()) {
                const FloodEntry cur = frontier.top();
                frontier.pop();
                const int32_t cx = static_cast<int32_t>(cur.cell % RW);
                const int32_t cy = static_cast<int32_t>(cur.cell / RW);
                for (int k = 0; k < 8; ++k) {
                    const int32_t qx = cx + kNbX[k];
                    const int32_t qy = cy + kNbY[k];
                    if (qx < 0 || qy < 0 || qx >= static_cast<int32_t>(RW) || qy >= static_cast<int32_t>(RH)) continue;
                    const uint32_t q = static_cast<uint32_t>(qy) * RW + static_cast<uint32_t>(qx);
                    if (closed[q] != 0u) continue;
                    closed[q] = 1u;
                    recv[q] = cur.cell;
                    filled[q] = std::max(route_h[q], cur.h);
                    frontier.push({filled[q], flood_order++, q});
                }
            }

            auto curves = inputs[0].curves ? std::make_shared<CurveNetwork>(*inputs[0].curves)
                                           : std::make_shared<CurveNetwork>();
            std::size_t total_river_cells = 0; // Distinct cells covered by any river channel
            uint32_t rivers_traced = 0;
            uint32_t rivers_over_budget = 0;
            double total_river_length = 0.0;
            std::vector<uint8_t> route_used(RN, 0u);

            // Spring candidates are drawn in world metres (5 % border on each side) and ranked by the mean lattice
            // height over a ~2 % window, so the chosen spring does not depend on the grid resolution either.
            const float margin_x = 0.05f * extent_x;
            const float margin_z = 0.05f * extent_z;
            const int32_t score_r = static_cast<int32_t>(std::max(1u, n_long / 100u));
            auto route_cell = [](float w, float pitch_axis, uint32_t count) -> uint32_t {
                if (!(pitch_axis > 0.0f) || !(w > 0.0f)) return 0u;
                return static_cast<uint32_t>(std::min(static_cast<float>(count - 1u), w / pitch_axis));
            };
            auto spring_score = [&](uint32_t rx, uint32_t ry) -> float {
                const int32_t x0 = std::max(0, static_cast<int32_t>(rx) - score_r);
                const int32_t x1 = std::min(static_cast<int32_t>(RW) - 1, static_cast<int32_t>(rx) + score_r);
                const int32_t y0 = std::max(0, static_cast<int32_t>(ry) - score_r);
                const int32_t y1 = std::min(static_cast<int32_t>(RH) - 1, static_cast<int32_t>(ry) + score_r);
                double sum = 0.0;
                for (int32_t y = y0; y <= y1; ++y) {
                    for (int32_t x = x0; x <= x1; ++x) {
                        sum += static_cast<double>(route_h[static_cast<std::size_t>(y) * RW + static_cast<std::size_t>(x)]);
                    }
                }
                return static_cast<float>(sum / static_cast<double>((x1 - x0 + 1) * (y1 - y0 + 1)));
            };

            // Centreline smoothing length in metres (not in lattice nodes): bends tighter than the channel itself are
            // removed, which also makes the traced length insensitive to node-scale detail.
            const float route_pitch = std::max(1.0e-3f, 0.5f * (pitch_x + pitch_z));
            const float smooth_nodes = std::max(0.4f * width_m, 1.5f * route_pitch) / route_pitch;
            const int smooth_passes = static_cast<int>(std::clamp(std::round(2.0f * smooth_nodes * smooth_nodes), 2.0f, 200.0f));

            // Upper bound on carve work (cell visits) across all rivers, so wide rivers on very fine grids cannot
            // stall the cook. Rivers that would exceed it are skipped and reported in the metadata.
            double carve_budget = 1.5e9;
            const float step_m = 1.15f * min_cell;
            const std::size_t max_fine = 4u * (static_cast<std::size_t>(W) + H) + 16u;

            for (uint32_t r = 0; r < n_rivers; ++r) {
                // Independent stream per river: hashing (not adding) the river index keeps river r of seed S from
                // being river r-1 of a neighbouring seed.
                const uint32_t rseed = hash_u32(hash_u32(seed) ^ ((r + 1u) * 0x9E3779B9u));

                // Pick a high spring point deterministically
                float spring_x = 0.5f * extent_x, spring_z = 0.5f * extent_z;
                uint32_t spring_cell = route_cell(spring_z, pitch_z, RH) * RW + route_cell(spring_x, pitch_x, RW);
                float best_h = -std::numeric_limits<float>::infinity();
                for (uint32_t k = 0; k < 48; ++k) {
                    const float cand_x = margin_x + hash_unit_f32(rseed, k, 1u) * (extent_x - 2.0f * margin_x);
                    const float cand_z = margin_z + hash_unit_f32(rseed, k, 2u) * (extent_z - 2.0f * margin_z);
                    const uint32_t rx = route_cell(cand_x, pitch_x, RW);
                    const uint32_t ry = route_cell(cand_z, pitch_z, RH);
                    const float hv = spring_score(rx, ry);
                    if (hv > best_h) {
                        best_h = hv;
                        spring_x = cand_x;
                        spring_z = cand_z;
                        spring_cell = ry * RW + rx;
                    }
                }

                // --- 2. Follow the drainage receivers down to the lake level, an earlier river, or the border ---
                std::vector<uint32_t> chain;
                {
                    uint32_t c = spring_cell;
                    for (std::size_t guard = 0; guard < RN; ++guard) {
                        chain.push_back(c);
                        if (route_used[c] != 0u) break;       // Confluence with a river traced earlier
                        if (filled[c] <= lake_level) break;   // Reached the lake surface
                        const uint32_t nxt = recv[c];
                        if (nxt == c || nxt == UINT32_MAX) break; // Left the map
                        c = nxt;
                    }
                }
                if (chain.size() < 2) continue;

                // Centreline control points in world metres (spring first, then lattice node centres).
                std::vector<float> px(chain.size()), pz(chain.size());
                for (std::size_t i = 0; i < chain.size(); ++i) {
                    px[i] = (static_cast<float>(chain[i] % RW) + 0.5f) * pitch_x;
                    pz[i] = (static_cast<float>(chain[i] / RW) + 0.5f) * pitch_z;
                }
                px[0] = spring_x;
                pz[0] = spring_z;
                // Remove the 8-direction staircase and sub-channel wiggles (end points stay fixed).
                for (int pass = 0; pass < smooth_passes; ++pass) {
                    float prev_x = px[0], prev_z = pz[0];
                    for (std::size_t i = 1; i + 1 < px.size(); ++i) {
                        const float cur_x = px[i], cur_z = pz[i];
                        px[i] = 0.25f * prev_x + 0.5f * cur_x + 0.25f * px[i + 1];
                        pz[i] = 0.25f * prev_z + 0.5f * cur_z + 0.25f * pz[i + 1];
                        prev_x = cur_x;
                        prev_z = cur_z;
                    }
                }

                // Resample by arc length at ~1.15 cells (same marching step as before, now in metres).
                std::vector<float> acc(px.size(), 0.0f);
                for (std::size_t i = 1; i < px.size(); ++i) {
                    const float ddx = px[i] - px[i - 1], ddz = pz[i] - pz[i - 1];
                    acc[i] = acc[i - 1] + std::sqrt(ddx * ddx + ddz * ddz);
                }
                const float total_len = acc.back();
                if (!(total_len > 0.5f * min_cell)) continue;
                std::size_t nf = static_cast<std::size_t>(std::ceil(total_len / step_m)) + 1u;
                nf = std::clamp<std::size_t>(nf, 2u, max_fine);
                const float ds = total_len / static_cast<float>(nf - 1u);
                std::vector<float> fx(nf), fz(nf);
                {
                    std::size_t seg = 0;
                    for (std::size_t j = 0; j < nf; ++j) {
                        const float s = (j + 1u == nf) ? total_len : ds * static_cast<float>(j);
                        while (seg + 2u < px.size() && acc[seg + 1u] < s) ++seg;
                        const float seg_len = acc[seg + 1u] - acc[seg];
                        const float t = (seg_len > 1e-6f) ? std::clamp((s - acc[seg]) / seg_len, 0.0f, 1.0f) : 0.0f;
                        fx[j] = px[seg] + (px[seg + 1u] - px[seg]) * t;
                        fz[j] = pz[seg] + (pz[seg + 1u] - pz[seg]) * t;
                    }
                }

                // Gentle sinusoidal meander (phase from the seed), tapered at both ends and suppressed wherever it
                // would push the channel up the valley side.
                {
                    const float meander_amp = std::min(0.3f * width_m, 0.6f * rad_m);
                    const float meander_len = std::max(7.5f * width_m, 8.0f * ds);
                    const float meander_k = kTwoPi / meander_len;
                    const float meander_phase = hash_unit_f32(rseed, 0u, 3u) * kTwoPi;
                    std::vector<float> off(nf, 0.0f), nrm_x(nf, 0.0f), nrm_z(nf, 0.0f);
                    for (std::size_t j = 1; j + 1u < nf; ++j) {
                        float tx = fx[j + 1u] - fx[j - 1u], tz = fz[j + 1u] - fz[j - 1u];
                        const float tl = std::sqrt(tx * tx + tz * tz);
                        if (!(tl > 1e-6f)) continue;
                        tx /= tl;
                        tz /= tl;
                        nrm_x[j] = -tz;
                        nrm_z[j] = tx;
                        const float s = ds * static_cast<float>(j);
                        const float taper = std::clamp(std::min(s, total_len - s) / (0.5f * meander_len), 0.0f, 1.0f);
                        float o = meander_amp * taper * std::sin(meander_k * s + meander_phase);
                        const float h0 = sample_src(fx[j], fz[j]);
                        bool ok = false;
                        for (int attempt = 0; attempt < 3 && !ok; ++attempt) {
                            const float h1 = sample_src(fx[j] + nrm_x[j] * o, fz[j] + nrm_z[j] * o);
                            if (h1 <= h0 + 0.2f * carve_d) ok = true;
                            else o *= 0.5f;
                        }
                        off[j] = ok ? o : 0.0f;
                    }
                    for (int pass = 0; pass < 2; ++pass) {
                        float prev_o = off[0];
                        for (std::size_t j = 1; j + 1u < nf; ++j) {
                            const float cur_o = off[j];
                            off[j] = 0.25f * prev_o + 0.5f * cur_o + 0.25f * off[j + 1u];
                            prev_o = cur_o;
                        }
                    }
                    for (std::size_t j = 1; j + 1u < nf; ++j) {
                        fx[j] = std::clamp(fx[j] + nrm_x[j] * off[j], 0.0f, extent_x);
                        fz[j] = std::clamp(fz[j] + nrm_z[j] * off[j], 0.0f, extent_z);
                    }
                }

                // --- 3. Monotone water-surface profile from the uncarved heights along the centreline ---
                //   lo[j] = lowest ground met so far (would cut straight through every bump),
                //   hi[j] = highest ground still ahead (would pond behind every bump, never cutting).
                // surf = max(lo, hi - breach) is non-increasing downstream: sills up to 'breach' are cut through and
                // anything taller ponds the reach behind it, so surf never drops more than 'breach' below the ground.
                std::vector<float> ground(nf), surf(nf);
                {
                    for (std::size_t j = 0; j < nf; ++j) {
                        const float g = sample_src(fx[j], fz[j]);
                        ground[j] = std::isfinite(g) ? g : (j > 0u ? ground[j - 1u] : max_h);
                    }
                    float hi = ground[nf - 1u];
                    for (std::size_t j = nf; j-- > 0u;) {
                        hi = std::max(hi, ground[j]);
                        surf[j] = hi;
                    }
                    const float breach = 0.4f * carve_d;
                    float lo = ground[0];
                    for (std::size_t j = 0; j < nf; ++j) {
                        lo = std::min(lo, ground[j]);
                        surf[j] = std::max(lo, surf[j] - breach);
                    }
                }
                // The river ends where its surface meets the lake level.
                for (std::size_t j = 0; j < nf; ++j) {
                    if (surf[j] <= lake_level) {
                        nf = j + 1u;
                        break;
                    }
                }
                if (nf < 2u) continue;
                const float river_len = ds * static_cast<float>(nf - 1u);

                // Channel depth ramps in over the first ~92 m below the spring (40 marching steps at the reference
                // 2 m cell). The bed is never more than carve_depth below the input ground on the centreline, and the
                // water level (non-increasing downstream) always stays above the bed:
                //   bed >= surf - carve * ramp,  water = surf - carve * (ramp - 0.45)  ->  water - bed >= 0.05 * carve
                //   at a sill (ground = surf + 0.4 * carve): bed = surf - 0.6 * carve < water.
                std::vector<float> bed(nf), water(nf);
                for (std::size_t j = 0; j < nf; ++j) {
                    const float ramp = 0.4f + 0.6f * std::min(1.0f, ds * static_cast<float>(j) / 92.0f);
                    bed[j] = std::max(surf[j] - carve_d * ramp, ground[j] - carve_d);
                    water[j] = surf[j] - carve_d * (ramp - 0.45f);
                }

                // --- 4. Carve by distance to the centreline. Segment length ~ half the channel radius. ---
                const std::size_t seg_stride = std::max<std::size_t>(1u, static_cast<std::size_t>(std::lround(std::min(0.5f * rad_m / ds, 1.0e6f))));
                const std::size_t seg_count = (nf - 1u + seg_stride - 1u) / seg_stride;
                {
                    const double seg_len = static_cast<double>(ds) * static_cast<double>(seg_stride);
                    const double box_x = std::min(static_cast<double>(W), (2.0 * halo_m + seg_len) / cell_x + 2.0);
                    const double box_z = std::min(static_cast<double>(H), (2.0 * halo_m + seg_len) / cell_z + 2.0);
                    const double estimate = static_cast<double>(seg_count) * box_x * box_z;
                    if (estimate > carve_budget) {
                        ++rivers_over_budget;
                        continue;
                    }
                    carve_budget -= estimate;
                }

                for (std::size_t ja = 0; ja + 1u < nf; ja += seg_stride) {
                    const std::size_t jb = std::min(ja + seg_stride, nf - 1u);
                    const float ax = fx[ja], az = fz[ja];
                    const float bx = fx[jb], bz = fz[jb];
                    const float bed_a = bed[ja], bed_b = bed[jb];
                    const float water_a = water[ja], water_b = water[jb];

                    const int32_t gx0 = clamp_index(std::floor((static_cast<double>(std::min(ax, bx)) - halo_m) / cell_x), 0, last_x);
                    const int32_t gx1 = clamp_index(std::ceil((static_cast<double>(std::max(ax, bx)) + halo_m) / cell_x), 0, last_x);
                    const int32_t gz0 = clamp_index(std::floor((static_cast<double>(std::min(az, bz)) - halo_m) / cell_z), 0, last_z);
                    const int32_t gz1 = clamp_index(std::ceil((static_cast<double>(std::max(az, bz)) + halo_m) / cell_z), 0, last_z);

                    for (int32_t gz = gz0; gz <= gz1; ++gz) {
                        const float wz = static_cast<float>(gz) * cell_z;
                        for (int32_t gx = gx0; gx <= gx1; ++gx) {
                            const float wx = static_cast<float>(gx) * cell_x;
                            float t = 0.0f;
                            const float d = river_segment_distance(wx, wz, ax, az, bx, bz, t);
                            const std::size_t idx = static_cast<std::size_t>(gz) * W + static_cast<std::size_t>(gx);
                            if (d <= rad_m) {
                                const float tt = 1.0f - (d / rad_m);
                                const float smooth = tt * tt * (3.0f - 2.0f * tt);
                                const float bed_h = bed_a + (bed_b - bed_a) * t;
                                // Blend from the INPUT height, keep the minimum: idempotent, order-independent.
                                const float target_h = src[idx] * (1.0f - smooth) + bed_h * smooth;
                                if (target_h < heights[idx]) heights[idx] = target_h;
                                if (smooth > 0.0f && water_mask[idx] <= 0.0f) ++total_river_cells;
                                water_mask[idx] = std::max(water_mask[idx], smooth);
                                // Nominal channel depth, or the real depth where the river ponds behind a sill.
                                const float pond = (water_a + (water_b - water_a) * t) - heights[idx];
                                const float depth = smooth * std::max(carve_d * 0.6f, std::isfinite(pond) ? pond : 0.0f);
                                water_depth[idx] = std::max(water_depth[idx], depth);
                                moisture[idx] = 1.0f;
                            } else if (d <= halo_m) {
                                const float mt = 1.0f - (d - rad_m) / (halo_m - rad_m);
                                moisture[idx] = std::max(moisture[idx], mt * 0.85f);
                            }
                        }
                    }
                }

                // River polyline: one sample every ~9 m (at most 2048 per river), always including the mouth.
                CurveEdge re;
                re.id = static_cast<uint32_t>(curves->edges.size());
                re.road_class = RoadClass::River;
                re.width = width_m;
                // Rivers are free curves, not part of the street graph: downstream city / navigation operators treat
                // every CurveNode as a street intersection (city centre = mean of nodes, one waypoint per node), so
                // no nodes are created for them. UINT32_MAX marks "no node" instead of aliasing node 0.
                re.start_node = UINT32_MAX;
                re.end_node = UINT32_MAX;
                {
                    std::size_t sample_stride = std::max<std::size_t>(1u, static_cast<std::size_t>(std::lround(std::min(9.2f / ds, 1.0e6f))));
                    sample_stride = std::max(sample_stride, (nf + 2047u) / 2048u);
                    for (std::size_t j = 0; j < nf; j += sample_stride) {
                        re.samples.push_back({fx[j], water[j], fz[j]});
                    }
                    if ((nf - 1u) % sample_stride != 0u) {
                        re.samples.push_back({fx[nf - 1u], water[nf - 1u], fz[nf - 1u]});
                    }
                }
                if (re.samples.size() >= 2) {
                    curves->edges.push_back(std::move(re));
                    ++rivers_traced;
                    total_river_length += static_cast<double>(river_len);
                }
                for (const uint32_t c : chain) route_used[c] = 1u;
            }

            // Flood lowland lake basins below lake_level
            std::size_t lake_cells = 0;
            for (std::size_t i = 0; i < heights.size(); ++i) {
                if (heights[i] < lake_level) {
                    water_mask[i] = 1.0f;
                    water_depth[i] = std::max(water_depth[i], lake_level - heights[i]);
                    moisture[i] = 1.0f;
                    ++lake_cells;
                }
            }

            auto out_hf = std::make_shared<Heightfield>(in_hf);
            out_hf->set_layer("height", std::move(heights));
            out_hf->set_layer("water_mask", std::move(water_mask));
            out_hf->set_layer("water_depth", std::move(water_depth));
            out_hf->set_layer("moisture", std::move(moisture));

            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.curves = std::move(curves);
            res.output.metadata["hydrology_river_cells"] = std::to_string(total_river_cells);
            res.output.metadata["hydrology_lake_cells"] = std::to_string(lake_cells);
            res.output.metadata["hydrology_lake_level_m"] = std::to_string(lake_level);
            res.output.metadata["hydrology_rivers"] = std::to_string(rivers_traced);
            res.output.metadata["hydrology_river_length_m"] = std::to_string(total_river_length);
            if (rivers_over_budget > 0u) {
                res.output.metadata["hydrology_rivers_skipped_cost"] = std::to_string(rivers_over_budget);
            }
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. biome.climate_seasons (Solar Insolation, Temperature, Seasonal Snow & North-Facing Moss/Weathering!)
    reg.register_op({
        "biome.climate_seasons",
        "Biome",
        "Computes physically-motivated solar insolation, temperature lapse rate, seasonal snow accumulation (Spring/Summer/Autumn/Winter), and damp north-facing moss/weathering masks.",
        1,
        1,
        {
            {"season", "Season (0=Spring,1=Summer,2=Autumn,3=Winter)", "Controls snowline & foliage warmth", int64_t{3}},
            {"base_temp_c", "Base Temperature (C)", "Sea-level temperature in Celsius", 14.0},
            {"snow_strength", "Snow Accumulation", "Multiplier on seasonal snow cover", 1.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "biome.climate_seasons requires a Heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = required_height(in_hf, ctx, res);
            if (!hcol) return res;
            auto moist_col = optional_layer(in_hf, "moisture", ctx, &res.pcie_download_bytes);

            const uint32_t W = in_hf.width, H = in_hf.height;
            const int64_t season = std::clamp<int64_t>(param_i64(node, "season", 3), 0, 3);
            const float base_t = param_f32(node, "base_temp_c", 14.0, -120.0, 120.0);
            const float snow_k = param_f32(node, "snow_strength", 1.0, 0.0, 2.5);
            const float season_offset = (season == 3) ? -14.0f : ((season == 2) ? -3.0f : ((season == 0) ? 0.0f : 6.0f));
            const float cell_x = safe_cell(in_hf.cell_size_x()), cell_z = safe_cell(in_hf.cell_size_z());
            const Vec3f sun_dir = normalize({0.45f, 0.72f, 0.52f});

            std::vector<float> insolation(static_cast<std::size_t>(W) * H, 0.5f);
            std::vector<float> temperature(static_cast<std::size_t>(W) * H, base_t);
            std::vector<float> snow_mask(static_cast<std::size_t>(W) * H, 0.0f);
            std::vector<float> moss_mask(static_cast<std::size_t>(W) * H, 0.0f);
            std::vector<double> row_snow(H, 0.0);

            parallel_for(0, H, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
            for (uint32_t y = static_cast<uint32_t>(row_begin); y < row_end; ++y) {
                double snow_sum = 0.0;
                for (uint32_t x = 0; x < W; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                    const uint32_t xm = (x > 0) ? x - 1 : 0, xp = (x + 1 < W) ? x + 1 : W - 1;
                    const uint32_t ym = (y > 0) ? y - 1 : 0, yp = (y + 1 < H) ? y + 1 : H - 1;
                    const std::size_t row = static_cast<std::size_t>(y) * W;
                    const float dx = span_gradient((*hcol)[row + xm], (*hcol)[row + xp], xm, xp, cell_x);
                    const float dz = span_gradient((*hcol)[static_cast<std::size_t>(ym) * W + x],
                                                   (*hcol)[static_cast<std::size_t>(yp) * W + x], ym, yp, cell_z);
                    const Vec3f n = normalize({-dx, 1.0f, -dz});

                    const float sun_n = std::clamp(n.x * sun_dir.x + n.y * sun_dir.y + n.z * sun_dir.z, 0.0f, 1.0f);
                    insolation[idx] = sun_n;

                    // Atmospheric lapse rate: valleys remain warmer so dark granite cliffs & forest valleys show through!
                    const float h = (*hcol)[idx];
                    const float temp = base_t + season_offset - h * 0.085f + (sun_n - 0.5f) * 4.5f;
                    temperature[idx] = temp;

                    // Realistic snow deposition: snow SLIDES OFF steep granite cliff faces (n.y < 0.78)!
                    const float cold = std::clamp((1.0f - temp) / 7.5f, 0.0f, 1.0f);
                    const float flat = std::clamp((n.y - 0.74f) / 0.18f, 0.0f, 1.0f);
                    const float sn = std::clamp(cold * flat * flat * snow_k, 0.0f, 1.0f);
                    snow_mask[idx] = sn;
                    snow_sum += sn;

                    // North-facing shaded & moist rock/soil grows weathering moss
                    const float moist = moist_col ? (*moist_col)[idx] : 0.35f;
                    const float north_shade = std::clamp(-n.z * 0.5f + 0.5f, 0.0f, 1.0f) * (1.0f - sun_n * 0.5f);
                    moss_mask[idx] = std::clamp(north_shade * (0.4f + 0.6f * moist) * (1.0f - sn), 0.0f, 1.0f);
                }
                row_snow[y] = snow_sum;
            }
            });
            double snow_sum = 0.0;
            for (const double v : row_snow) snow_sum += v;

            auto out_hf = std::make_shared<Heightfield>(in_hf);
            out_hf->set_layer("insolation", std::move(insolation));
            out_hf->set_layer("temperature", std::move(temperature));
            out_hf->set_layer("snow_mask", std::move(snow_mask));
            out_hf->set_layer("weathering_moss", std::move(moss_mask));

            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.metadata["biome_season"] = std::to_string(season);
            res.output.metadata["biome_snow_coverage"] =
                std::to_string(snow_sum / static_cast<double>(static_cast<std::size_t>(W) * H));
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 3. terrain.splatmaps (Normalized 4-channel RGBA UE5 Landscape & Shaderixel weightmap export!)
    reg.register_op({
        "terrain.splatmaps",
        "Export",
        "Generates and exports a normalized 4-channel RGBA landscape splatmap PNG (R=Grass, G=Rock, B=WaterBank/Mud, A=Snow/Asphalt) for UE5 Landscape & Shaderixel.",
        1,
        1,
        {
            {"path", "Output Splatmap PNG", "Destination RGBA weightmap PNG path", std::string("seedxel_splatmap.png")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "terrain.splatmaps requires a Heightfield on input 0";
                return res;
            }
            const auto& hf = *inputs[0].heightfield;
            auto hcol = required_height(hf, ctx, res);
            if (!hcol) return res;
            // "slope" is produced GPU-resident by terrain.masks_gpu. Heightfield::layer() only returns layers that
            // already have a CPU mirror, so reading it directly made the rock channel depend on whether some other
            // node (or a viewport preview) had downloaded the layer earlier. optional_layer() always resolves it.
            auto slope_col = optional_layer(hf, "slope", ctx, &res.pcie_download_bytes);
            auto water_col = optional_layer(hf, "water_mask", ctx, &res.pcie_download_bytes);
            auto snow_col = optional_layer(hf, "snow_mask", ctx, &res.pcie_download_bytes);
            auto road_col = optional_layer(hf, "road_mask", ctx, &res.pcie_download_bytes);

            const uint32_t W = hf.width, H = hf.height;
            // Non-finite layer values fall back to the neutral default instead of reaching the uint8 casts.
            auto finite_value = [](float v, float fallback) { return std::isfinite(v) ? v : fallback; };
            std::vector<uint8_t> rgba(static_cast<std::size_t>(W) * H * 4u, 0);
            parallel_for(0, static_cast<std::size_t>(W) * H, kRowGrain * W, [&](std::size_t cell_begin, std::size_t cell_end) {
            for (std::size_t i = cell_begin; i < cell_end; ++i) {
                const float sl = slope_col ? finite_value((*slope_col)[i], 0.1f) : 0.1f;
                const float wt = water_col ? finite_value((*water_col)[i], 0.0f) : 0.0f;
                const float sn = snow_col ? finite_value((*snow_col)[i], 0.0f) : 0.0f;
                const float rd = road_col ? finite_value((*road_col)[i], 0.0f) : 0.0f;

                float w_rock = std::clamp((sl - 0.35f) * 2.5f, 0.0f, 1.0f);
                float w_bank = std::clamp(wt, 0.0f, 1.0f);
                float w_top = std::clamp(std::max(sn, rd), 0.0f, 1.0f);
                float w_grass = std::max(0.05f, 1.0f - std::min(1.0f, w_rock + w_bank + w_top));
                const float sum = w_grass + w_rock + w_bank + w_top;
                const uint8_t r = static_cast<uint8_t>(std::round((w_grass / sum) * 255.0f));
                const uint8_t g = static_cast<uint8_t>(std::round((w_rock / sum) * 255.0f));
                const uint8_t b = static_cast<uint8_t>(std::round((w_bank / sum) * 255.0f));
                const uint8_t a = static_cast<uint8_t>(255 - std::min<int>(255, int(r) + int(g) + int(b)));
                rgba[i * 4 + 0] = r;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = b;
                rgba[i * 4 + 3] = a;
            }
            });

            const std::string out_path = param_str(node, "path", "seedxel_splatmap.png");
            if (!write_png_rgba8(out_path, W, H, rgba.data(), &res.error)) return res;
            res.output = inputs[0];
            res.output.metadata["splatmap_png"] = out_path;
            res.written_files = {out_path};
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 4. foliage.generate_tree (True 3D Recursive L-System Procedural Tree Generator!)
    reg.register_op({
        "foliage.generate_tree",
        "Foliage",
        "Generates a complete 3D procedural branching tree PolyMesh (tapered trunk, recursive limbs, twigs, and foliage clusters) ready for MeshShade/UE5 or Copy-to-Points.",
        0,
        1,
        {
            {"height_m", "Tree Height (m)", "Main trunk height in meters", 9.0},
            {"trunk_radius_m", "Trunk Radius (m)", "Base trunk radius", 0.42},
            {"levels", "Branching Depth (1..4)", "Recursive limb generations", int64_t{3}},
            {"seed", "Seed", "Deterministic tree species/growth seed", int64_t{505}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const float trunk_h = param_f32(node, "height_m", 9.0, 1.5, 45.0);
            const float trunk_r = param_f32(node, "trunk_radius_m", 0.42, 0.05, 3.0);
            const uint32_t max_lvl = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "levels", 3), 1, 4));
            const uint32_t seed = param_seed(node, "seed", 505);

            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            uint32_t branch_counter = 0;

            struct BranchJob { Vec3f start; Vec3f dir; float len; float rad; uint32_t lvl; };
            std::vector<BranchJob> stack;
            stack.push_back({{0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, trunk_h * 0.48f, trunk_r, 0u});

            while (!stack.empty()) {
                const BranchJob bj = stack.back();
                stack.pop_back();
                ++branch_counter;

                const Vec3f end = bj.start + bj.dir * bj.len;
                const float r_end = bj.rad * 0.66f;
                append_branch_segment(*pos, *nrm, *uv, *idx, bj.start, end, bj.rad, r_end, bj.lvl == 0 ? 7u : 5u);

                if (bj.lvl >= max_lvl) {
                    append_leaf_cluster(*pos, *nrm, *uv, *idx, end, std::max(0.55f, bj.len * 0.45f));
                    continue;
                }

                const uint32_t children = (bj.lvl == 0) ? 4u : 3u;
                for (uint32_t c = 0; c < children; ++c) {
                    const uint32_t salt = branch_counter * 37u + c * 11u;
                    const float az = (static_cast<float>(c) + hash_unit_f32(seed, salt, 1u) * 0.5f) * (kTwoPi / static_cast<float>(children));
                    const float spread = 0.42f + hash_unit_f32(seed, salt, 2u) * 0.35f;
                    Vec3f child_dir = normalize({
                        bj.dir.x + std::cos(az) * spread,
                        std::max(0.25f, bj.dir.y + 0.15f),
                        bj.dir.z + std::sin(az) * spread,
                    });
                    const float t_attach = (bj.lvl == 0 && c > 0) ? (0.62f + 0.35f * hash_unit_f32(seed, salt, 3u)) : 1.0f;
                    const Vec3f origin = bj.start + (end - bj.start) * t_attach;
                    stack.push_back({origin, child_dir, bj.len * (0.66f + 0.12f * hash_unit_f32(seed, salt, 4u)),
                                     r_end * 0.85f, bj.lvl + 1u});
                }
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = pos; m->normals = nrm; m->uvs = uv; m->indices = idx;
            m->material_name = "SeedxelProceduralTree";
            m->residency = BufferResidency::CpuOnly;
            res.output.mesh = std::move(m);
            res.output.metadata["tree_branches"] = std::to_string(branch_counter);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 5. foliage.ivy_climb (Procedural Ivy Vines Climbing Building Facades!)
    reg.register_op({
        "foliage.ivy_climb",
        "Foliage",
        "Grows realistic branching ivy vines climbing up exterior building facades in a CityLayout (preferring lower/moist walls).",
        1,
        1,
        {
            {"vines_per_building", "Vines / Building", "Number of climbing vine stems per building", int64_t{3}},
            {"max_climb_ratio", "Max Climb Height Ratio", "Fraction of building height reached by vines (0.2..1.0)", 0.72},
            {"seed", "Seed", "Growth seed", int64_t{808}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "foliage.ivy_climb requires a CityLayout on input 0";
                return res;
            }
            const uint32_t vpb = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "vines_per_building", 3), 1, 16));
            const float ratio = param_f32(node, "max_climb_ratio", 0.72, 0.1, 1.0);
            const uint32_t seed = param_seed(node, "seed", 808);

            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            std::size_t vine_count = 0;

            for (const auto& b : inputs[0].city->buildings) {
                const float bh = static_cast<float>(b.floors) * b.floor_height_m;
                const float hw = b.width_m * 0.5f;
                const float hd = b.depth_m * 0.5f;
                // Skip degenerate footprints instead of feeding NaN / negative sizes into the segment counts.
                if (!(std::isfinite(bh) && std::isfinite(hw) && std::isfinite(hd)) || bh <= 0.0f || hw <= 0.0f || hd <= 0.0f) continue;
                // Lateral sway range; collapses to the facade centre on very narrow buildings (no inverted clamp).
                const float sway_lim = std::max(0.0f, hw - 0.3f);
                for (uint32_t v = 0; v < vpb; ++v) {
                    const uint32_t salt = b.id * 97u + v * 17u;
                    // Per-vine stream for the per-segment sway. (Adding the segment index to 'salt' made different
                    // vines / buildings share sway values: 97*b + 17*v + 7*s is not injective.)
                    const uint32_t sway_seed = hash_u32(seed ^ hash_u32(salt + 0x9E3779B9u));
                    const float max_y = bh * ratio * (0.45f + 0.55f * hash_unit_f32(seed, salt, 1u));
                    float lx = (hash_unit_f32(seed, salt, 2u) - 0.5f) * (b.width_m * 0.8f);
                    const float lz = (v % 2 == 0) ? (hd + 0.08f) : (-hd - 0.08f);
                    const uint32_t segs = static_cast<uint32_t>(std::clamp(max_y / 0.85f, 3.0f, 512.0f));
                    Vec3f prev = b.local_to_world({lx, 0.0f, lz});
                    for (uint32_t s = 1; s <= segs; ++s) {
                        const float t = static_cast<float>(s) / static_cast<float>(segs);
                        lx = std::clamp(lx + (hash_unit_f32(sway_seed, s, 3u) - 0.5f) * 0.65f, -sway_lim, sway_lim);
                        const Vec3f cur = b.local_to_world({lx, max_y * t, lz});
                        append_branch_segment(*pos, *nrm, *uv, *idx, prev, cur, 0.06f * (1.0f - t * 0.5f), 0.04f, 4u);
                        if (s % 2 == 0) {
                            append_leaf_cluster(*pos, *nrm, *uv, *idx, cur, 0.28f);
                        }
                        prev = cur;
                    }
                    ++vine_count;
                }
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = pos; m->normals = nrm; m->uvs = uv; m->indices = idx;
            m->material_name = "SeedxelClimbingIvy";
            m->residency = BufferResidency::CpuOnly;
            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.output.metadata["ivy_vines_grown"] = std::to_string(vine_count);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 6. terrain.geology_strata (Sedimentary Rock Terraces, Tectonic Fault Uplift & Physical Cliff Talus Scree Aprons!)
    reg.register_op({
        "terrain.geology_strata",
        "Terrain",
        "Applies geological sedimentary rock strata benches, subtle tectonic fault uplift, and physical talus/scree rock debris aprons at cliff bases (outputs 'talus_mask').",
        1,
        1,
        {
            {"strata_strength", "Strata Terrace Strength", "Intensity of sedimentary horizontal rock benches (0..1)", 0.35},
            {"strata_step_m", "Strata Step Height (m)", "Vertical spacing between geological strata ledges", 14.0},
            {"fault_angle_deg", "Tectonic Fault Angle (deg)", "Strike orientation of geological fault plane", 32.0},
            {"fault_uplift_m", "Fault Uplift (m)", "Vertical uplift displacement across the tectonic fault", 10.0},
            {"talus_iterations", "Talus Repose Steps", "Number of thermal talus/scree deposition steps", int64_t{8}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "terrain.geology_strata requires a Heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = required_height(in_hf, ctx, res);
            if (!hcol) return res;

            const uint32_t W = in_hf.width, H = in_hf.height;
            const float cell_x = safe_cell(in_hf.cell_size_x()), cell_z = safe_cell(in_hf.cell_size_z());
            const float s_str = param_f32(node, "strata_strength", 0.35, 0.0, 1.0);
            const float s_step = param_f32(node, "strata_step_m", 14.0, 3.0, 60.0);
            constexpr float kPi = 3.14159265358979323846f;
            // Bounded and finite: an infinite angle turns cos/sin (and then every height) into NaN.
            const float f_ang = param_f32(node, "fault_angle_deg", 32.0, -3600.0, 3600.0) * (kPi / 180.0f);
            const float f_lift = param_f32(node, "fault_uplift_m", 10.0, -40.0, 40.0);
            const int talus_iters = static_cast<int>(std::clamp<int64_t>(param_i64(node, "talus_iterations", 8), 0, 40));

            std::vector<float> heights = *hcol;
            std::vector<float> talus_mask(static_cast<std::size_t>(W) * H, 0.0f);
            const float nx = std::cos(f_ang), nz = std::sin(f_ang);
            const float cx_mid = in_hf.world_size_x * 0.5f, cz_mid = in_hf.world_size_z * 0.5f;

            // 1. Tectonic fault uplift + sedimentary strata benching
            parallel_for(0, H, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
            for (std::size_t y = row_begin; y < row_end; ++y) {
                const float wz = static_cast<float>(y) * cell_z;
                for (uint32_t x = 0; x < W; ++x) {
                    const float wx = static_cast<float>(x) * cell_x;
                    const std::size_t idx = y * W + x;
                    float h = heights[idx];

                    // Smooth S-curve tectonic fault displacement
                    const float signed_d = (wx - cx_mid) * nx + (wz - cz_mid) * nz;
                    const float fault_t = 0.5f + 0.5f * std::tanh(signed_d / 85.0f);
                    h += fault_t * f_lift;

                    // Sedimentary rock strata ledges (stronger at mid-to-high elevations)
                    const float warp = 2.8f * std::sin(wx * 0.012f + wz * 0.009f);
                    const float phase = (h + warp) / s_step;
                    const float terr = (std::floor(phase) + std::pow(phase - std::floor(phase), 1.85f)) * s_step - warp;
                    h = h * (1.0f - s_str * 0.55f) + terr * (s_str * 0.55f);
                    heights[idx] = h;
                }
            }
            });

            // 2. Physical Talus / Scree Apron Deposition at steep cliff bases (angle of repose ~33 deg)
            const float max_diff = std::tan(33.0f * kPi / 180.0f) * std::min(cell_x, cell_z);
            // Two passes per step: every cell first decides what it sheds, then collects its own loss and what its four
            // neighbours shed towards it. Each pass only writes the cell it visits.
            std::vector<float> shed_rate(talus_iters > 0 ? heights.size() : 0u, 0.0f); // Moved height per metre of excess slope
            std::vector<float> next(shed_rate.size(), 0.0f);
            for (int it = 0; it < talus_iters; ++it) {
                parallel_for(0, H, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
                    for (std::size_t y = std::max<std::size_t>(1, row_begin); y < row_end && y + 1 < H; ++y) {
                        const float* h = heights.data() + y * W;
                        float* rate = shed_rate.data() + y * W;
                        for (std::ptrdiff_t x = 1; x + 1 < static_cast<std::ptrdiff_t>(W); ++x) {
                            const float limit = h[x] - max_diff;
                            const float excess = std::max(0.0f, limit - h[x - 1]) + std::max(0.0f, limit - h[x + 1]) +
                                                 std::max(0.0f, limit - h[x - static_cast<std::ptrdiff_t>(W)]) +
                                                 std::max(0.0f, limit - h[x + static_cast<std::ptrdiff_t>(W)]);
                            rate[x] = excess > 1e-4f ? std::min(0.22f, max_diff * 0.5f / excess) : 0.0f;
                        }
                    }
                });
                parallel_for(0, H, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
                    for (std::size_t y = row_begin; y < row_end; ++y) {
                        for (std::size_t x = 0; x < W; ++x) {
                            const std::size_t idx = y * W + x;
                            const float hc = heights[idx];
                            float gain = 0.0f, loss = 0.0f;
                            const auto exchange = [&](std::size_t nb) {
                                gain += std::max(0.0f, heights[nb] - hc - max_diff) * shed_rate[nb];
                                loss += std::max(0.0f, hc - heights[nb] - max_diff) * shed_rate[idx];
                            };
                            if (y > 0) exchange(idx - W);
                            if (x > 0) exchange(idx - 1);
                            if (x + 1 < W) exchange(idx + 1);
                            if (y + 1 < H) exchange(idx + W);
                            next[idx] = hc + (gain - loss);
                            talus_mask[idx] = std::min(1.0f, talus_mask[idx] + gain * 0.35f);
                        }
                    }
                });
                heights.swap(next);
            }

            std::size_t talus_cells = 0;
            for (float v : talus_mask) if (v > 0.2f) ++talus_cells;

            auto out_hf = std::make_shared<Heightfield>(in_hf);
            out_hf->set_layer("height", std::move(heights));
            out_hf->set_layer("talus_mask", std::move(talus_mask));
            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.metadata["geology_talus_cells"] = std::to_string(talus_cells);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 4. terrain.bedrock_erosion_and_waterfalls (Two-Layer Hard Bedrock + Soft Soil Erosion & Cliff Waterfalls!)
    reg.register_op({
        "terrain.bedrock_erosion_and_waterfalls",
        "Terrain",
        "Simulates differential two-layer erosion (hard stratified bedrock vs soft erodible soil) producing exposed canyon cliffs, 'bedrock_mask', 'soil_depth', and 'waterfall_mask' on steep flow drops.",
        1,
        1,
        {
            {"soil_depth_m", "Initial Soil Depth (m)", "Nominal soft regolith thickness over bedrock", 4.5},
            {"erosion_steps", "Differential Steps", "Number of coupled soil/bedrock incision passes", int64_t{10}},
            {"canyon_strength", "Canyon Incision", "Strength of channel scouring through soft soil to bedrock", 0.55},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "terrain.bedrock_erosion_and_waterfalls requires a Heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = required_height(in_hf, ctx, res);
            if (!hcol) return res;
            FloatColumnPtr flow_col = optional_layer(in_hf, "flow", ctx, &res.pcie_download_bytes);

            const uint32_t W = in_hf.width, H = in_hf.height;
            const std::size_t N = static_cast<std::size_t>(W) * H;
            const float cell_x = safe_cell(in_hf.cell_size_x()), cell_z = safe_cell(in_hf.cell_size_z());
            const float init_soil = param_f32(node, "soil_depth_m", 4.5, 0.5, 20.0);
            const int steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "erosion_steps", 10), 1, 40));
            const float canyon_k = param_f32(node, "canyon_strength", 0.55, 0.0, 1.5);

            std::vector<float> bedrock(N), soil(N, init_soil);
            parallel_for(0, H, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
            for (uint32_t y = static_cast<uint32_t>(row_begin); y < row_end; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                    const float h = (*hcol)[idx];
                    // Steeper slopes start with thinner soil mantle over hard bedrock strata
                    const uint32_t xm = (x > 0) ? x - 1 : x, xp = (x + 1 < W) ? x + 1 : x;
                    const uint32_t ym = (y > 0) ? y - 1 : y, yp = (y + 1 < H) ? y + 1 : y;
                    const float hL = (*hcol)[static_cast<std::size_t>(y) * W + xm];
                    const float hR = (*hcol)[static_cast<std::size_t>(y) * W + xp];
                    const float hD = (*hcol)[static_cast<std::size_t>(ym) * W + x];
                    const float hU = (*hcol)[static_cast<std::size_t>(yp) * W + x];
                    const float gx = span_gradient(hL, hR, xm, xp, cell_x);
                    const float gz = span_gradient(hD, hU, ym, yp, cell_z);
                    const float sl = std::sqrt(gx * gx + gz * gz);
                    const float s_d = init_soil * std::clamp(1.0f - sl * 1.15f, 0.12f, 1.0f);
                    soil[idx] = s_d;
                    bedrock[idx] = h - s_d;
                }
            }
            });

            // Coupled differential erosion: soft soil scours 6x faster than hard bedrock strata -> exposes crisp rock benches & canyon walls!
            // Both layers are updated from the state at the start of the pass: cells first choose what they scour and where it
            // goes, then collect their own loss and what neighbours sent them. Each pass only writes the cell it visits.
            std::vector<float> surface(N), scour(N, 0.0f), bedrock_loss(N, 0.0f);
            std::vector<uint8_t> target(N, 0u); // 0 = nothing leaves, else 1 left, 2 right, 3 up (y - 1), 4 down (y + 1)
            for (int it = 0; it < steps; ++it) {
                parallel_for(0, N, kRowGrain * W, [&](std::size_t b, std::size_t e) {
                    for (std::size_t i = b; i < e; ++i) surface[i] = bedrock[i] + soil[i];
                });
                parallel_for(0, H, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
                    for (std::size_t y = std::max<std::size_t>(1, row_begin); y < row_end && y + 1 < H; ++y) {
                        for (std::size_t x = 1; x + 1 < W; ++x) {
                            const std::size_t idx = y * W + x;
                            const float hc = surface[idx];
                            const float lowest = std::min(std::min(surface[idx - 1], surface[idx + 1]), std::min(surface[idx - W], surface[idx + W]));
                            const float max_drop = hc - lowest;
                            target[idx] = 0u;
                            if (!(max_drop > 0.25f)) continue;
                            const float flow_v = flow_col ? (*flow_col)[idx] : 0.0f;
                            const float fl = (flow_col && std::isfinite(flow_v)) ? std::clamp(flow_v * 0.5f, 0.1f, 3.0f) : 0.4f;
                            target[idx] = surface[idx - 1] == lowest ? 1u : (surface[idx + 1] == lowest ? 2u : (surface[idx - W] == lowest ? 3u : 4u));
                            scour[idx] = std::min(soil[idx], max_drop * 0.14f * canyon_k * fl);
                            // Hard bedrock erodes slowly, preserving crisp stratigraphic canyon steps
                            bedrock_loss[idx] = soil[idx] < 0.25f ? max_drop * 0.022f * canyon_k * fl : 0.0f;
                        }
                    }
                });
                parallel_for(0, H, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
                    for (std::size_t y = row_begin; y < row_end; ++y) {
                        for (std::size_t x = 0; x < W; ++x) {
                            const std::size_t idx = y * W + x;
                            float received = 0.0f;
                            if (y > 0 && target[idx - W] == 4u) received += scour[idx - W];
                            if (x > 0 && target[idx - 1] == 2u) received += scour[idx - 1];
                            if (x + 1 < W && target[idx + 1] == 1u) received += scour[idx + 1];
                            if (y + 1 < H && target[idx + W] == 3u) received += scour[idx + W];
                            float change = received * 0.65f; // 35% carried downstream, 65% deposited as valley alluvium
                            if (target[idx] != 0u) {
                                change -= scour[idx];
                                bedrock[idx] -= bedrock_loss[idx];
                            }
                            soil[idx] = std::max(0.0f, soil[idx] + change);
                        }
                    }
                });
            }

            std::vector<float> heights(N), bedrock_mask(N, 0.0f), waterfall_mask(N, 0.0f);
            std::size_t exposed_bedrock_cells = 0;
            std::size_t waterfall_cells = 0;
            parallel_for(0, N, kRowGrain * W, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) {
                    heights[i] = bedrock[i] + soil[i];
                    bedrock_mask[i] = std::clamp(1.0f - soil[i] / std::max(0.5f, init_soil * 0.55f), 0.0f, 1.0f);
                }
            });
            parallel_for(0, H, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
                for (std::size_t y = std::max<std::size_t>(2, row_begin); y < row_end && y + 2 < H; ++y) {
                    for (std::size_t x = 2; x + 2 < W; ++x) {
                        const std::size_t idx = y * W + x;
                        const float fl = flow_col ? (*flow_col)[idx] : 0.0f;
                        const float gx = (heights[idx + 1] - heights[idx - 1]) / (2.0f * cell_x);
                        const float gz = (heights[idx + W] - heights[idx - W]) / (2.0f * cell_z);
                        const float sl = std::sqrt(gx * gx + gz * gz);
                        if (sl > 0.42f && (fl > 1.15f || bedrock_mask[idx] > 0.72f)) {
                            waterfall_mask[idx] = std::clamp(sl * (fl > 0.5f ? 1.0f : 0.5f), 0.0f, 1.0f);
                        }
                    }
                }
            });
            for (std::size_t i = 0; i < N; ++i) {
                if (bedrock_mask[i] > 0.5f) ++exposed_bedrock_cells;
                if (waterfall_mask[i] > 0.55f) ++waterfall_cells;
            }

            auto out_hf = std::make_shared<Heightfield>(in_hf);
            out_hf->set_layer("height", std::move(heights));
            out_hf->set_layer("bedrock_mask", std::move(bedrock_mask));
            out_hf->set_layer("soil_depth", std::move(soil));
            out_hf->set_layer("waterfall_mask", std::move(waterfall_mask));
            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.metadata["bedrock_exposed_cells"] = std::to_string(exposed_bedrock_cells);
            res.output.metadata["waterfall_cells"] = std::to_string(waterfall_cells);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 5. world.generate_countryside (Voronoi Agricultural Fields + Terraced Vineyards + High-Voltage Power Pylons + Waterfalls!)
    reg.register_op({
        "world.generate_countryside",
        "World",
        "Generates peri-urban Voronoi agricultural patchwork fields (wheat, ploughed loam, pasture, terraced slope vineyards), rural hedgerows, high-voltage power transmission pylons, and extracts cliff waterfalls.",
        1,
        1,
        {
            {"field_count", "Agricultural Field Count", "Number of Voronoi countryside parcels around the city", int64_t{26}},
            {"pylon_spacing_m", "Power Pylon Spacing (m)", "Distance between high-voltage transmission towers", 105.0},
            {"seed", "Seed", "Deterministic RNG seed", int64_t{7070}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "world.generate_countryside requires a Heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = required_height(in_hf, ctx, res);
            if (!hcol) return res;
            if (!(std::isfinite(in_hf.world_size_x) && std::isfinite(in_hf.world_size_z) &&
                  in_hf.world_size_x > 0.0f && in_hf.world_size_z > 0.0f)) {
                res.error = "world.generate_countryside requires a heightfield with a finite, positive world size";
                return res;
            }

            const uint32_t W = in_hf.width, H = in_hf.height;
            const std::size_t N = static_cast<std::size_t>(W) * H;
            const float cell_x = safe_cell(in_hf.cell_size_x()), cell_z = safe_cell(in_hf.cell_size_z());
            const int32_t last_x = static_cast<int32_t>(W) - 1;
            const int32_t last_z = static_cast<int32_t>(H) - 1;
            const uint32_t field_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "field_count", 26), 4, 120));
            const float pylon_sp = param_f32(node, "pylon_spacing_m", 105.0, 40.0, 250.0);
            const uint32_t seed = param_seed(node, "seed", 7070);

            // optional_layer() verifies the element count, so these masks can be indexed with any cell index < N.
            FloatColumnPtr urban_mask = optional_layer(in_hf, "urban_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr bldg_mask = optional_layer(in_hf, "building_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr road_mask = optional_layer(in_hf, "road_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr water_mask = optional_layer(in_hf, "water_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr wf_mask = optional_layer(in_hf, "waterfall_mask", ctx, &res.pcie_download_bytes);

            auto city = inputs[0].city ? std::make_shared<CityLayout>(*inputs[0].city) : std::make_shared<CityLayout>();
            std::vector<float> heights = *hcol;
            std::vector<float> crop_mask(N, 0.0f); // Encodes crop_type/5.0 for terrain shader patchwork!

            // World position -> nearest-lower cell index (NaN-safe, always inside the grid).
            auto cell_of = [](float w, float world_size, uint32_t count) -> uint32_t {
                const float u = w / world_size;
                const float uc = (u == u) ? std::clamp(u, 0.0f, 1.0f) : 0.0f;
                return std::min(count - 1u, static_cast<uint32_t>(uc * static_cast<float>(count - 1u)));
            };
            auto sample_grid = [&](const std::vector<float>* col, float wx, float wz) -> float {
                if (!col || col->size() != N) return 0.0f;
                const uint32_t gx = cell_of(wx, in_hf.world_size_x, W);
                const uint32_t gy = cell_of(wz, in_hf.world_size_z, H);
                return (*col)[static_cast<std::size_t>(gy) * W + gx];
            };
            auto slope_at = [&](float wx, float wz) -> float {
                const uint32_t gx = cell_of(wx, in_hf.world_size_x, W);
                const uint32_t gy = cell_of(wz, in_hf.world_size_z, H);
                const uint32_t x0 = gx > 0 ? gx - 1 : gx, x1 = gx + 1 < W ? gx + 1 : gx;
                const uint32_t y0 = gy > 0 ? gy - 1 : gy, y1 = gy + 1 < H ? gy + 1 : gy;
                const float dx = span_gradient(heights[static_cast<std::size_t>(gy) * W + x0],
                                               heights[static_cast<std::size_t>(gy) * W + x1], x0, x1, cell_x);
                const float dz = span_gradient(heights[static_cast<std::size_t>(y0) * W + gx],
                                               heights[static_cast<std::size_t>(y1) * W + gx], y0, y1, cell_z);
                return std::sqrt(dx * dx + dz * dz);
            };

            // 1. Place Peri-Urban Agricultural Parcels (Golden Wheat, Ploughed Loam, Pasture & Slope Terraced Vineyards!)
            const float cx_mid = in_hf.world_size_x * 0.5f, cz_mid = in_hf.world_size_z * 0.5f;
            // Field ring around the city: 260 m .. 0.46 * world. On worlds too small for that ring (outer radius
            // <= 260 m, i.e. under ~565 m) the fixed inner radius and 55 m border used to reject every candidate, so
            // both scale with the world there. Larger worlds keep the original values exactly.
            const float min_world = std::min(in_hf.world_size_x, in_hf.world_size_z);
            const float ring_outer = min_world * 0.46f;
            const float ring_inner = (ring_outer > 260.0f) ? 260.0f : ring_outer * 0.45f;
            const float field_border = std::min(55.0f, min_world * 0.12f);
            city->agricultural_fields.clear();
            for (uint32_t i = 0; i < field_n * 3u && city->agricultural_fields.size() < field_n; ++i) {
                const float ang = hash_unit_f32(seed, i, 1u) * 6.2831853f;
                const float rad = ring_inner + hash_unit_f32(seed, i, 2u) * (ring_outer - ring_inner);
                const float fx = cx_mid + std::cos(ang) * rad;
                const float fz = cz_mid + std::sin(ang) * rad;
                if (fx < field_border || fx > in_hf.world_size_x - field_border ||
                    fz < field_border || fz > in_hf.world_size_z - field_border) continue;
                if (sample_grid(urban_mask.get(), fx, fz) > 0.10f) continue;
                if (sample_grid(bldg_mask.get(), fx, fz) > 0.05f) continue;
                if (sample_grid(road_mask.get(), fx, fz) > 0.10f) continue;
                if (sample_grid(water_mask.get(), fx, fz) > 0.05f) continue;
                const float sl = slope_at(fx, fz);
                if (sl > 0.44f) continue;

                bool too_close = false;
                for (const auto& ef : city->agricultural_fields) {
                    const float dx = fx - ef.centroid.x, dz = fz - ef.centroid.z;
                    if (dx * dx + dz * dz < 68.0f * 68.0f) { too_close = true; break; }
                }
                if (too_close) continue;

                AgriculturalField fld;
                fld.id = static_cast<uint32_t>(city->agricultural_fields.size()) + 1u;
                const float fy = sample_grid(&heights, fx, fz);
                fld.centroid = {fx, fy, fz};
                fld.is_vineyard = (sl > 0.16f);
                fld.crop_type = fld.is_vineyard ? 3u : static_cast<uint8_t>(i % 3u);
                fld.row_yaw_rad = hash_unit_f32(seed, i, 3u) * 3.14159f;

                const float fw = 34.0f + hash_unit_f32(seed, i, 4u) * 24.0f;
                const float fd = 28.0f + hash_unit_f32(seed, i, 5u) * 22.0f;
                const float c = std::cos(fld.row_yaw_rad), s = std::sin(fld.row_yaw_rad);
                const float corners[4][2] = {{-fw * 0.5f, -fd * 0.5f}, {fw * 0.5f, -fd * 0.5f}, {fw * 0.5f, fd * 0.5f}, {-fw * 0.5f, fd * 0.5f}};
                for (const auto& co : corners) {
                    const float px = fx + co[0] * c - co[1] * s;
                    const float pz = fz + co[0] * s + co[1] * c;
                    fld.polygon.push_back({px, sample_grid(&heights, px, pz), pz});
                }

                // Stamp crop_mask + gentle hillside vineyard terracing!
                const float max_r = std::max(fw, fd) * 0.65f;
                const int32_t x0 = clamp_index(std::floor(static_cast<double>(fx - max_r) / cell_x), 0, last_x);
                const int32_t x1 = clamp_index(std::ceil(static_cast<double>(fx + max_r) / cell_x), 0, last_x);
                const int32_t z0 = clamp_index(std::floor(static_cast<double>(fz - max_r) / cell_z), 0, last_z);
                const int32_t z1 = clamp_index(std::ceil(static_cast<double>(fz + max_r) / cell_z), 0, last_z);
                for (int32_t gz = z0; gz <= z1; ++gz) {
                    const float wz = static_cast<float>(gz) * cell_z - fz;
                    for (int32_t gx = x0; gx <= x1; ++gx) {
                        const float wx = static_cast<float>(gx) * cell_x - fx;
                        const float lx = wx * c + wz * s;
                        const float lz = -wx * s + wz * c;
                        if (std::abs(lx) <= fw * 0.5f && std::abs(lz) <= fd * 0.5f) {
                            const std::size_t gidx = static_cast<std::size_t>(gz) * W + static_cast<std::size_t>(gx);
                            if (urban_mask && (*urban_mask)[gidx] > 0.15f) continue;
                            if (bldg_mask && (*bldg_mask)[gidx] > 0.10f) continue;
                            if (road_mask && (*road_mask)[gidx] > 0.15f) continue;
                            if (water_mask && (*water_mask)[gidx] > 0.08f) continue;
                            crop_mask[gidx] = static_cast<float>(fld.crop_type + 1u) * 0.25f;
                            if (fld.is_vineyard) {
                                // Subtle agricultural hillside terraces (2.2m steps)
                                const float step = 2.2f;
                                const float th = std::floor(heights[gidx] / step) * step + step * 0.5f;
                                heights[gidx] = heights[gidx] * 0.78f + th * 0.22f;
                            }
                        }
                    }
                }
                city->agricultural_fields.push_back(std::move(fld));
            }

            // 2. High-Voltage Steel Lattice Power Transmission Line sweeping across the rural hills!
            city->power_pylons.clear();
            // Margins shrink on tiny worlds so the line stays left-to-right and the clamp range never inverts.
            const float px_margin = std::min(48.0f, in_hf.world_size_x * 0.1f);
            const float pz_margin = std::min(36.0f, in_hf.world_size_z * 0.25f);
            const float px_start = px_margin, px_end = in_hf.world_size_x - px_margin;
            const float pz_base = in_hf.world_size_z * 0.87f;
            const int n_pylons = std::clamp(static_cast<int>(std::min((px_end - px_start) / pylon_sp, 4096.0f)), 4, 4096);
            for (int pi = 0; pi <= n_pylons; ++pi) {
                const float t = static_cast<float>(pi) / static_cast<float>(n_pylons);
                const float px = px_start + t * (px_end - px_start);
                const float pz = std::clamp(pz_base - std::sin(t * 3.14159f) * 58.0f, pz_margin, in_hf.world_size_z - pz_margin);
                if (sample_grid(water_mask.get(), px, pz) > 0.15f) continue;
                if (sample_grid(bldg_mask.get(), px, pz) > 0.15f) continue;
                const float py = sample_grid(&heights, px, pz);
                city->power_pylons.push_back({{px, py, pz}, 0.0f, 22.0f});
            }
            // Every pylon faces along the line. The last one reuses the direction of the incoming span (it used to
            // point back at its predecessor, i.e. 180 degrees off the rest of the line).
            for (std::size_t i = 0; i < city->power_pylons.size(); ++i) {
                const bool has_next = (i + 1 < city->power_pylons.size());
                if (!has_next && i == 0) continue;
                const std::size_t from = has_next ? i : i - 1;
                const std::size_t to = has_next ? i + 1 : i;
                const Vec3f d = city->power_pylons[to].pos - city->power_pylons[from].pos;
                city->power_pylons[i].yaw_rad = std::atan2(d.x, d.z);
            }

            // 3. Extract 3D Cliff Waterfalls from steep flow/river drops!
            city->waterfalls.clear();
            if (wf_mask) {
                for (uint32_t y = 8; y + 8 < H && city->waterfalls.size() < 4u; y += 8) {
                    for (uint32_t x = 8; x + 8 < W && city->waterfalls.size() < 4u; x += 8) {
                        const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                        if ((*wf_mask)[idx] < 0.58f) continue;
                        const float wx = static_cast<float>(x) * cell_x;
                        const float wz = static_cast<float>(y) * cell_z;
                        if (urban_mask && (*urban_mask)[idx] > 0.2f) continue;
                        // Trace steepest descent 6 cells to find plunge pool base
                        uint32_t bx = x, by = y;
                        for (int s = 0; s < 7; ++s) {
                            float best_h = heights[static_cast<std::size_t>(by) * W + bx];
                            uint32_t nx = bx, ny = by;
                            for (int dy = -1; dy <= 1; ++dy) {
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const uint32_t cx2 = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(bx) + dx, 1, static_cast<int>(W) - 2));
                                    const uint32_t cy2 = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(by) + dy, 1, static_cast<int>(H) - 2));
                                    const float nh = heights[static_cast<std::size_t>(cy2) * W + cx2];
                                    if (nh < best_h) { best_h = nh; nx = cx2; ny = cy2; }
                                }
                            }
                            if (nx == bx && ny == by) break;
                            bx = nx; by = ny;
                        }
                        const float top_h = heights[idx];
                        const float bot_h = heights[static_cast<std::size_t>(by) * W + bx];
                        const float drop = top_h - bot_h;
                        if (drop < 5.5f) continue;
                        bool far_ok = true;
                        for (const auto& ew : city->waterfalls) {
                            const float ddx = wx - ew.top_pos.x, ddz = wz - ew.top_pos.z;
                            if (ddx * ddx + ddz * ddz < 85.0f * 85.0f) { far_ok = false; break; }
                        }
                        if (!far_ok) continue;
                        city->waterfalls.push_back({
                            {wx, top_h + 0.4f, wz},
                            {static_cast<float>(bx) * cell_x, bot_h + 0.3f, static_cast<float>(by) * cell_z},
                            7.5f,
                            drop,
                        });
                    }
                }
            }

            auto out_hf = std::make_shared<Heightfield>(in_hf);
            out_hf->set_layer("height", std::move(heights));
            out_hf->set_layer("crop_mask", std::move(crop_mask));
            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.city = std::move(city);
            res.output.metadata["countryside_fields"] = std::to_string(res.output.city->agricultural_fields.size());
            res.output.metadata["countryside_pylons"] = std::to_string(res.output.city->power_pylons.size());
            res.output.metadata["countryside_waterfalls"] = std::to_string(res.output.city->waterfalls.size());
            if (res.output.city->agricultural_fields.empty()) {
                // Explicit, non-fatal diagnosis instead of a silent empty result.
                res.output.metadata["countryside_note"] =
                    "no agricultural field could be placed (world too small, too steep, or fully urban / water)";
            }
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 6. edit.paint_zone_mask (Interactive Viewport / MCP Brush Painting for Zones, Parks, Water & Sculpting!)
    reg.register_op({
        "edit.paint_zone_mask",
        "Edit",
        "Applies JSON brush strokes in order, on top of what is already painted. Building zones (Downtown, Commercial, Residential, "
        "Industrial, Park, Historic) and Forest fill the brush disc in 'zone_paint' and feed 'park_mask' / 'urban_mask' with a smooth falloff; "
        "a 'density' value (-1..1) paints 'density_paint', repeated strokes adding up; Water digs a basin; Raise and Lower sculpt; "
        "Erase clears zone and density.",
        1,
        1,
        {
            {"strokes_json", "Brush Strokes JSON", "JSON array of {x, z, radius, zone, strength, density} strokes; zone \"Density\" paints the density alone", std::string("[]")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "edit.paint_zone_mask requires a Heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = required_height(in_hf, ctx, res);
            if (!hcol) return res;

            nlohmann::json strokes;
            try {
                strokes = nlohmann::json::parse(param_str(node, "strokes_json", "[]"));
            } catch (const std::exception& e) {
                res.error = std::string("Invalid strokes_json: ") + e.what();
                return res;
            }
            if (!strokes.is_array()) {
                res.error = "strokes_json must be a JSON array";
                return res;
            }

            const uint32_t W = in_hf.width, H = in_hf.height;
            const std::size_t N = static_cast<std::size_t>(W) * H;
            const float cx = safe_cell(in_hf.cell_size_x()), cz = safe_cell(in_hf.cell_size_z());
            const int32_t last_x = static_cast<int32_t>(W) - 1;
            const int32_t last_z = static_cast<int32_t>(H) - 1;

            std::vector<float> heights = *hcol;
            // optional_layer() resolves GPU-resident layers and rejects layers whose size is not W*H, so a stale or
            // device-only mask can no longer be silently replaced by zeros or indexed out of bounds.
            auto mask_copy = [&](const char* name) -> std::vector<float> {
                const auto col = optional_layer(in_hf, name, ctx, &res.pcie_download_bytes);
                return col ? *col : std::vector<float>(N, 0.0f);
            };
            std::vector<float> park_m = mask_copy("park_mask");
            std::vector<float> urban_m = mask_copy("urban_mask");
            std::vector<float> water_m = mask_copy("water_mask");

            std::vector<float> zone_p = mask_copy("zone_paint");
            std::vector<float> density_p = mask_copy("density_paint");
            const bool has_depth = in_hf.hybrid_layer("water_depth") != nullptr;
            const bool has_moisture = in_hf.hybrid_layer("moisture") != nullptr;
            std::vector<float> depth_m, moisture_m;

            std::size_t applied = 0;
            for (const auto& js : strokes) {
                if (!js.is_object()) continue;
                // json_f32 / json_str never throw: a stroke such as {"x": "12"} or {"zone": 3} falls back to the
                // default instead of aborting the whole cook with a nlohmann type_error.
                const float sx = json_f32(js, "x", in_hf.world_size_x * 0.5f);
                const float sz = json_f32(js, "z", in_hf.world_size_z * 0.5f);
                const float rad = std::clamp(json_f32(js, "radius", 36.0f), 4.0f, 300.0f);
                const float str = std::clamp(json_f32(js, "strength", 1.0f), 0.05f, 5.0f);
                const bool has_density = js.contains("density");
                const std::string zone_name = js.contains("zone") ? json_str(js, "zone", "") : (has_density ? "Density" : "Park");
                const ZoneBrush* brush = find_zone_brush(zone_name);
                if (!brush) {
                    res.error = "edit.paint_zone_mask: unknown zone '" + (zone_name.empty() ? js["zone"].dump() : zone_name) +
                                "' in stroke " + std::to_string(applied) + " (expected " + zone_brush_names() + ")";
                    return res;
                }
                if (!(std::isfinite(sx) && std::isfinite(sz))) continue;
                const float density = has_density ? std::clamp(json_f32(js, "density", 0.0f), -1.0f, 1.0f)
                                                  : (brush->kind == ZoneBrushKind::Density ? 0.5f : 0.0f);
                if (brush->kind == ZoneBrushKind::Water && depth_m.empty()) {
                    depth_m = mask_copy("water_depth");
                    if (!has_depth) {
                        // Same depth that renderers assume for a mask without a depth layer.
                        for (std::size_t k = 0; k < N; ++k) depth_m[k] = water_m[k] * 2.5f;
                    }
                    if (has_moisture) moisture_m = mask_copy("moisture");
                }

                const int32_t x0 = clamp_index(std::floor(static_cast<double>(sx - rad) / cx), 0, last_x);
                const int32_t x1 = clamp_index(std::ceil(static_cast<double>(sx + rad) / cx), 0, last_x);
                const int32_t z0 = clamp_index(std::floor(static_cast<double>(sz - rad) / cz), 0, last_z);
                const int32_t z1 = clamp_index(std::ceil(static_cast<double>(sz + rad) / cz), 0, last_z);
                for (int32_t gz = z0; gz <= z1; ++gz) {
                    const float wz = static_cast<float>(gz) * cz;
                    for (int32_t gx = x0; gx <= x1; ++gx) {
                        const float wx = static_cast<float>(gx) * cx;
                        const float d = std::sqrt((wx - sx) * (wx - sx) + (wz - sz) * (wz - sz));
                        if (d > rad) continue;
                        const float t = 1.0f - (d / rad);
                        const float fall = t * t * (3.0f - 2.0f * t);
                        const std::size_t idx = static_cast<std::size_t>(gz) * W + static_cast<std::size_t>(gx);
                        const float paint = fall * str;
                        switch (brush->kind) {
                            case ZoneBrushKind::Green:
                                park_m[idx] = std::min(1.0f, park_m[idx] + paint);
                                urban_m[idx] *= (1.0f - fall * 0.85f);
                                break;
                            case ZoneBrushKind::Urban:
                                urban_m[idx] = std::max(urban_m[idx], std::min(brush->urban_peak, urban_m[idx] + paint));
                                park_m[idx] *= (1.0f - fall * 0.85f);
                                break;
                            case ZoneBrushKind::Water:
                                water_m[idx] = std::min(1.0f, water_m[idx] + paint);
                                heights[idx] -= paint * 2.5f;
                                depth_m[idx] += paint * 2.5f;
                                if (has_moisture) moisture_m[idx] = std::max(moisture_m[idx], std::min(1.0f, paint));
                                break;
                            case ZoneBrushKind::Raise:
                                heights[idx] += paint * 8.0f;
                                break;
                            case ZoneBrushKind::Lower:
                                heights[idx] -= paint * 8.0f;
                                break;
                            case ZoneBrushKind::Erase:
                                zone_p[idx] = 0.0f;
                                density_p[idx] = 0.0f;
                                break;
                            case ZoneBrushKind::Density:
                                break;
                        }
                        if (brush->zone_value > 0) zone_p[idx] = static_cast<float>(brush->zone_value);
                        if (density > 0.0f) {
                            density_p[idx] = density_p[idx] > 0.0f ? std::min(1.0f, density_p[idx] + density * paint)
                                                                   : std::clamp(density * std::min(1.0f, str), 0.01f, 1.0f);
                        } else if (density < 0.0f) {
                            density_p[idx] = std::max(0.01f, (density_p[idx] > 0.0f ? density_p[idx] : 0.5f) + density * paint);
                        }
                    }
                }
                ++applied;
            }

            auto out_hf = std::make_shared<Heightfield>(in_hf);
            out_hf->set_layer("height", std::move(heights));
            out_hf->set_layer("park_mask", std::move(park_m));
            out_hf->set_layer("urban_mask", std::move(urban_m));
            out_hf->set_layer("water_mask", std::move(water_m));
            out_hf->set_layer("zone_paint", std::move(zone_p));
            out_hf->set_layer("density_paint", std::move(density_p));
            if (!depth_m.empty()) out_hf->set_layer("water_depth", std::move(depth_m));
            if (!moisture_m.empty()) out_hf->set_layer("moisture", std::move(moisture_m));
            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.metadata["paint_strokes_applied"] = std::to_string(applied);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
