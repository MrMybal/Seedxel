#include "sx/ops/world_ops.hpp"
#include "sx/core/image_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>

namespace sx::ops {

namespace {

constexpr float kTwoPi = 6.28318530718f;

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
    reg.register_op({
        "water.hydrology_rivers_lakes",
        "Hydrology",
        "Traces meandering steepest-descent rivers across the terrain, carves riverbeds/banks, floods lowland lakes, and outputs water_mask, water_depth, and moisture layers.",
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
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            const uint32_t W = in_hf.width;
            const uint32_t H = in_hf.height;
            const uint32_t n_rivers = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "river_count", 2), 1, 16));
            const float width_m = static_cast<float>(std::clamp(param_f64(node, "river_width_m", 14.0), 2.0, 80.0));
            const float carve_d = static_cast<float>(std::clamp(param_f64(node, "carve_depth_m", 5.5), 0.5, 40.0));
            const float lake_ratio = static_cast<float>(std::clamp(param_f64(node, "lake_level_ratio", 0.18), 0.0, 0.55));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 4242));

            std::vector<float> heights = *hcol;
            std::vector<float> water_mask(static_cast<std::size_t>(W) * H, 0.0f);
            std::vector<float> water_depth(static_cast<std::size_t>(W) * H, 0.0f);
            std::vector<float> moisture(static_cast<std::size_t>(W) * H, 0.15f);

            const auto stats = in_hf.compute_stats("height");
            const float lake_level = stats.min_value + (stats.max_value - stats.min_value) * lake_ratio;
            const float cell_x = in_hf.cell_size_x();
            const float cell_z = in_hf.cell_size_z();
            const int32_t rad_cells = std::max(2, static_cast<int32_t>(std::ceil((width_m * 0.5f) / cell_x)));

            auto curves = inputs[0].curves ? std::make_shared<CurveNetwork>(*inputs[0].curves)
                                           : std::make_shared<CurveNetwork>();
            std::size_t total_river_cells = 0;

            for (uint32_t r = 0; r < n_rivers; ++r) {
                // Pick a high spring point deterministically
                uint32_t best_x = W / 2, best_y = H / 2;
                float best_h = -1e9f;
                for (uint32_t k = 0; k < 48; ++k) {
                    const uint32_t tx = 12u + static_cast<uint32_t>(hash_unit_f32(seed + r * 31u, k, 1u) * static_cast<float>(W - 24u));
                    const uint32_t ty = 12u + static_cast<uint32_t>(hash_unit_f32(seed + r * 31u, k, 2u) * static_cast<float>(H - 24u));
                    const float hv = heights[static_cast<std::size_t>(ty) * W + tx];
                    if (hv > best_h) { best_h = hv; best_x = tx; best_y = ty; }
                }

                float fx = static_cast<float>(best_x);
                float fy = static_cast<float>(best_y);
                float vx = 0.0f, vy = 0.0f;
                float cur_elev = best_h;
                CurveEdge re;
                re.id = static_cast<uint32_t>(curves->edges.size());
                re.width = width_m;

                for (uint32_t step = 0; step < W * 2u; ++step) {
                    const int32_t ix = static_cast<int32_t>(std::round(fx));
                    const int32_t iy = static_cast<int32_t>(std::round(fy));
                    if (ix <= 2 || iy <= 2 || ix >= static_cast<int32_t>(W) - 3 || iy >= static_cast<int32_t>(H) - 3) break;

                    const float hL = heights[static_cast<std::size_t>(iy) * W + (ix - 1)];
                    const float hR = heights[static_cast<std::size_t>(iy) * W + (ix + 1)];
                    const float hD = heights[static_cast<std::size_t>(iy - 1) * W + ix];
                    const float hU = heights[static_cast<std::size_t>(iy + 1) * W + ix];
                    float gx = -(hR - hL);
                    float gy = -(hU - hD);
                    const float glen = std::sqrt(gx * gx + gy * gy);
                    if (glen > 1e-4f) { gx /= glen; gy /= glen; }
                    else { gx = std::cos(static_cast<float>(r) * 2.1f); gy = std::sin(static_cast<float>(r) * 2.1f); }

                    // Momentum + gentle sinusoidal meander
                    const float meander = std::sin(static_cast<float>(step) * 0.14f + static_cast<float>(r) * 1.7f) * 0.25f;
                    vx = vx * 0.72f + (gx - gy * meander) * 0.35f;
                    vy = vy * 0.72f + (gy + gx * meander) * 0.35f;
                    const float vlen = std::max(1e-4f, std::sqrt(vx * vx + vy * vy));
                    vx /= vlen; vy /= vlen;

                    // Monotonic downhill river elevation
                    cur_elev = std::min(cur_elev, heights[static_cast<std::size_t>(iy) * W + ix]);
                    const float bed_elev = cur_elev - carve_d * (0.4f + 0.6f * std::min(1.0f, static_cast<float>(step) / 40.0f));

                    if (step % 4 == 0) {
                        re.samples.push_back({fx * cell_x, bed_elev + carve_d * 0.45f, fy * cell_z});
                    }

                    // Carve smooth U-shaped river channel & paint moisture halo
                    const int32_t halo = rad_cells * 3;
                    for (int32_t dz = -halo; dz <= halo; ++dz) {
                        const int32_t ny = iy + dz;
                        if (ny < 0 || ny >= static_cast<int32_t>(H)) continue;
                        for (int32_t dx = -halo; dx <= halo; ++dx) {
                            const int32_t nx = ix + dx;
                            if (nx < 0 || nx >= static_cast<int32_t>(W)) continue;
                            const float d = std::sqrt(static_cast<float>(dx * dx + dz * dz));
                            const std::size_t idx = static_cast<std::size_t>(ny) * W + nx;
                            if (d <= static_cast<float>(rad_cells)) {
                                const float t = 1.0f - (d / static_cast<float>(rad_cells));
                                const float smooth = t * t * (3.0f - 2.0f * t);
                                const float target_h = heights[idx] * (1.0f - smooth) + bed_elev * smooth;
                                if (target_h < heights[idx]) heights[idx] = target_h;
                                water_mask[idx] = std::max(water_mask[idx], smooth);
                                water_depth[idx] = std::max(water_depth[idx], smooth * carve_d * 0.6f);
                                moisture[idx] = 1.0f;
                                ++total_river_cells;
                            } else if (d <= static_cast<float>(halo)) {
                                const float mt = 1.0f - (d - static_cast<float>(rad_cells)) / static_cast<float>(halo - rad_cells);
                                moisture[idx] = std::max(moisture[idx], mt * 0.85f);
                            }
                        }
                    }

                    fx += vx * 1.15f;
                    fy += vy * 1.15f;
                    if (cur_elev <= lake_level) break;
                }
                if (re.samples.size() >= 2) {
                    curves->edges.push_back(std::move(re));
                }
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
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;
            auto moist_col = in_hf.layer("moisture");

            const uint32_t W = in_hf.width, H = in_hf.height;
            const int64_t season = std::clamp<int64_t>(param_i64(node, "season", 3), 0, 3);
            const float base_t = static_cast<float>(param_f64(node, "base_temp_c", 14.0));
            const float snow_k = static_cast<float>(std::clamp(param_f64(node, "snow_strength", 1.0), 0.0, 2.5));
            const float season_offset = (season == 3) ? -14.0f : ((season == 2) ? -3.0f : ((season == 0) ? 0.0f : 6.0f));
            const float cell_x = in_hf.cell_size_x(), cell_z = in_hf.cell_size_z();
            const Vec3f sun_dir = normalize({0.45f, 0.72f, 0.52f});

            std::vector<float> insolation(static_cast<std::size_t>(W) * H, 0.5f);
            std::vector<float> temperature(static_cast<std::size_t>(W) * H, base_t);
            std::vector<float> snow_mask(static_cast<std::size_t>(W) * H, 0.0f);
            std::vector<float> moss_mask(static_cast<std::size_t>(W) * H, 0.0f);
            double snow_sum = 0.0;

            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                    const uint32_t xm = (x > 0) ? x - 1 : 0, xp = (x + 1 < W) ? x + 1 : W - 1;
                    const uint32_t ym = (y > 0) ? y - 1 : 0, yp = (y + 1 < H) ? y + 1 : H - 1;
                    const float dx = ((*hcol)[y * W + xp] - (*hcol)[y * W + xm]) / (2.0f * cell_x);
                    const float dz = ((*hcol)[yp * W + x] - (*hcol)[ym * W + x]) / (2.0f * cell_z);
                    const Vec3f n = normalize({-dx, 1.0f, -dz});

                    const float sun_n = std::clamp(n.x * sun_dir.x + n.y * sun_dir.y + n.z * sun_dir.z, 0.0f, 1.0f);
                    insolation[idx] = sun_n;

                    // Standard atmospheric lapse rate (~6.5 C per 1000m, boosted for game-scale peaks)
                    const float h = (*hcol)[idx];
                    const float temp = base_t + season_offset - h * 0.095f + (sun_n - 0.5f) * 3.5f;
                    temperature[idx] = temp;

                    // Snow collects where cold (< 1.5C) and slope is not sheer vertical cliff
                    const float cold = std::clamp((1.5f - temp) / 6.0f, 0.0f, 1.0f);
                    const float flat = std::clamp((n.y - 0.55f) / 0.35f, 0.0f, 1.0f);
                    const float sn = std::clamp(cold * flat * snow_k, 0.0f, 1.0f);
                    snow_mask[idx] = sn;
                    snow_sum += sn;

                    // North-facing shaded & moist rock/soil grows weathering moss
                    const float moist = moist_col ? (*moist_col)[idx] : 0.35f;
                    const float north_shade = std::clamp(-n.z * 0.5f + 0.5f, 0.0f, 1.0f) * (1.0f - sun_n * 0.5f);
                    moss_mask[idx] = std::clamp(north_shade * (0.4f + 0.6f * moist) * (1.0f - sn), 0.0f, 1.0f);
                }
            }

            auto out_hf = std::make_shared<Heightfield>(in_hf);
            out_hf->set_layer("insolation", std::move(insolation));
            out_hf->set_layer("temperature", std::move(temperature));
            out_hf->set_layer("snow_mask", std::move(snow_mask));
            out_hf->set_layer("weathering_moss", std::move(moss_mask));

            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.metadata["biome_season"] = std::to_string(season);
            res.output.metadata["biome_snow_coverage"] = std::to_string(snow_sum / static_cast<double>(W * H));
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
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;
            auto slope_col = hf.layer("slope");
            auto water_col = hf.layer("water_mask");
            auto snow_col = hf.layer("snow_mask");
            auto road_col = hf.layer("road_mask");

            const uint32_t W = hf.width, H = hf.height;
            std::vector<uint8_t> rgba(static_cast<std::size_t>(W) * H * 4u, 0);
            for (std::size_t i = 0; i < static_cast<std::size_t>(W) * H; ++i) {
                const float sl = slope_col ? (*slope_col)[i] : 0.1f;
                const float wt = water_col ? (*water_col)[i] : 0.0f;
                const float sn = snow_col ? (*snow_col)[i] : 0.0f;
                const float rd = road_col ? (*road_col)[i] : 0.0f;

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

            const std::string out_path = param_str(node, "path", "seedxel_splatmap.png");
            if (!write_png_rgba8(out_path, W, H, rgba.data(), &res.error)) return res;
            res.output = inputs[0];
            res.output.metadata["splatmap_png"] = out_path;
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
            const float trunk_h = static_cast<float>(std::clamp(param_f64(node, "height_m", 9.0), 1.5, 45.0));
            const float trunk_r = static_cast<float>(std::clamp(param_f64(node, "trunk_radius_m", 0.42), 0.05, 3.0));
            const uint32_t max_lvl = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "levels", 3), 1, 4));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 505));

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
            const float ratio = static_cast<float>(std::clamp(param_f64(node, "max_climb_ratio", 0.72), 0.1, 1.0));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 808));

            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            std::size_t vine_count = 0;

            for (const auto& b : inputs[0].city->buildings) {
                const float bh = static_cast<float>(b.floors) * b.floor_height_m;
                const float hw = b.width_m * 0.5f;
                const float hd = b.depth_m * 0.5f;
                for (uint32_t v = 0; v < vpb; ++v) {
                    const uint32_t salt = b.id * 97u + v * 17u;
                    const float max_y = bh * ratio * (0.45f + 0.55f * hash_unit_f32(seed, salt, 1u));
                    float lx = (hash_unit_f32(seed, salt, 2u) - 0.5f) * (b.width_m * 0.8f);
                    const float lz = (v % 2 == 0) ? (hd + 0.08f) : (-hd - 0.08f);
                    const uint32_t segs = std::max(3u, static_cast<uint32_t>(max_y / 0.85f));
                    Vec3f prev = b.local_to_world({lx, 0.0f, lz});
                    for (uint32_t s = 1; s <= segs; ++s) {
                        const float t = static_cast<float>(s) / static_cast<float>(segs);
                        lx = std::clamp(lx + (hash_unit_f32(seed, salt + s * 7u, 3u) - 0.5f) * 0.65f, -hw + 0.3f, hw - 0.3f);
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
}

} // namespace sx::ops
