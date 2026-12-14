#include "sx/ops/world_ops.hpp"
#include "sx/core/image_io.hpp"

#include <nlohmann/json.hpp>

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
                re.road_class = RoadClass::River;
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
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            const uint32_t W = in_hf.width, H = in_hf.height;
            const float cell_x = in_hf.cell_size_x(), cell_z = in_hf.cell_size_z();
            const float s_str = static_cast<float>(std::clamp(param_f64(node, "strata_strength", 0.35), 0.0, 1.0));
            const float s_step = static_cast<float>(std::clamp(param_f64(node, "strata_step_m", 14.0), 3.0, 60.0));
            constexpr float kPi = 3.14159265358979323846f;
            const float f_ang = static_cast<float>(param_f64(node, "fault_angle_deg", 32.0)) * (kPi / 180.0f);
            const float f_lift = static_cast<float>(std::clamp(param_f64(node, "fault_uplift_m", 10.0), -40.0, 40.0));
            const int talus_iters = static_cast<int>(std::clamp<int64_t>(param_i64(node, "talus_iterations", 8), 0, 40));

            std::vector<float> heights = *hcol;
            std::vector<float> talus_mask(static_cast<std::size_t>(W) * H, 0.0f);
            const float nx = std::cos(f_ang), nz = std::sin(f_ang);
            const float cx_mid = in_hf.world_size_x * 0.5f, cz_mid = in_hf.world_size_z * 0.5f;

            // 1. Tectonic fault uplift + sedimentary strata benching
            for (uint32_t y = 0; y < H; ++y) {
                const float wz = static_cast<float>(y) * cell_z;
                for (uint32_t x = 0; x < W; ++x) {
                    const float wx = static_cast<float>(x) * cell_x;
                    const std::size_t idx = static_cast<std::size_t>(y) * W + x;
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

            // 2. Physical Talus / Scree Apron Deposition at steep cliff bases (angle of repose ~33 deg)
            const float max_diff = std::tan(33.0f * kPi / 180.0f) * std::min(cell_x, cell_z);
            std::vector<float> delta(heights.size(), 0.0f);
            for (int it = 0; it < talus_iters; ++it) {
                std::fill(delta.begin(), delta.end(), 0.0f);
                for (uint32_t y = 1; y + 1 < H; ++y) {
                    for (uint32_t x = 1; x + 1 < W; ++x) {
                        const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                        const float hc = heights[idx];
                        const std::size_t nb[4] = {idx - 1, idx + 1, idx - W, idx + W};
                        float excess_sum = 0.0f;
                        float ex[4] = {0, 0, 0, 0};
                        for (int k = 0; k < 4; ++k) {
                            const float d = hc - heights[nb[k]] - max_diff;
                            if (d > 0.0f) { ex[k] = d; excess_sum += d; }
                        }
                        if (excess_sum > 1e-4f) {
                            const float move = std::min(excess_sum * 0.22f, max_diff * 0.5f);
                            delta[idx] -= move;
                            for (int k = 0; k < 4; ++k) {
                                if (ex[k] > 0.0f) {
                                    const float dep = move * (ex[k] / excess_sum);
                                    delta[nb[k]] += dep;
                                    talus_mask[nb[k]] = std::min(1.0f, talus_mask[nb[k]] + dep * 0.35f);
                                }
                            }
                        }
                    }
                }
                for (std::size_t i = 0; i < heights.size(); ++i) heights[i] += delta[i];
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
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;
            FloatColumnPtr flow_col;
            if (in_hf.hybrid_layer("flow")) {
                flow_col = resolve_heightfield_cpu(in_hf, "flow", ctx, &res.pcie_download_bytes);
            }

            const uint32_t W = in_hf.width, H = in_hf.height;
            const std::size_t N = static_cast<std::size_t>(W) * H;
            const float cell_x = in_hf.cell_size_x(), cell_z = in_hf.cell_size_z();
            const float init_soil = static_cast<float>(std::clamp(param_f64(node, "soil_depth_m", 4.5), 0.5, 20.0));
            const int steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "erosion_steps", 10), 1, 40));
            const float canyon_k = static_cast<float>(std::clamp(param_f64(node, "canyon_strength", 0.55), 0.0, 1.5));

            std::vector<float> bedrock(N), soil(N, init_soil);
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                    const float h = (*hcol)[idx];
                    // Steeper slopes start with thinner soil mantle over hard bedrock strata
                    const float hL = (*hcol)[static_cast<std::size_t>(y) * W + (x > 0 ? x - 1 : x)];
                    const float hR = (*hcol)[static_cast<std::size_t>(y) * W + (x + 1 < W ? x + 1 : x)];
                    const float hD = (*hcol)[static_cast<std::size_t>(y > 0 ? y - 1 : y) * W + x];
                    const float hU = (*hcol)[static_cast<std::size_t>(y + 1 < H ? y + 1 : y) * W + x];
                    const float gx = (hR - hL) / (2.0f * cell_x);
                    const float gz = (hU - hD) / (2.0f * cell_z);
                    const float sl = std::sqrt(gx * gx + gz * gz);
                    const float s_d = init_soil * std::clamp(1.0f - sl * 1.15f, 0.12f, 1.0f);
                    soil[idx] = s_d;
                    bedrock[idx] = h - s_d;
                }
            }

            // Coupled differential erosion: soft soil scours 6x faster than hard bedrock strata -> exposes crisp rock benches & canyon walls!
            std::vector<float> d_soil(N, 0.0f);
            for (int it = 0; it < steps; ++it) {
                std::fill(d_soil.begin(), d_soil.end(), 0.0f);
                for (uint32_t y = 1; y + 1 < H; ++y) {
                    for (uint32_t x = 1; x + 1 < W; ++x) {
                        const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                        const float hc = bedrock[idx] + soil[idx];
                        const std::size_t nb[4] = {idx - 1, idx + 1, idx - W, idx + W};
                        std::size_t best_nb = idx;
                        float max_drop = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            const float dh = hc - (bedrock[nb[k]] + soil[nb[k]]);
                            if (dh > max_drop) { max_drop = dh; best_nb = nb[k]; }
                        }
                        if (max_drop > 0.25f) {
                            const float fl = flow_col ? std::clamp((*flow_col)[idx] * 0.5f, 0.1f, 3.0f) : 0.4f;
                            const float scour = std::min(soil[idx], max_drop * 0.14f * canyon_k * fl);
                            d_soil[idx] -= scour;
                            d_soil[best_nb] += scour * 0.65f; // 35% carried downstream, 65% deposited as valley alluvium
                            if (soil[idx] < 0.25f) {
                                // Hard bedrock erodes slowly, preserving crisp stratigraphic canyon steps
                                bedrock[idx] -= max_drop * 0.022f * canyon_k * fl;
                            }
                        }
                    }
                }
                for (std::size_t i = 0; i < N; ++i) soil[i] = std::max(0.0f, soil[i] + d_soil[i]);
            }

            std::vector<float> heights(N), bedrock_mask(N, 0.0f), waterfall_mask(N, 0.0f);
            std::size_t exposed_bedrock_cells = 0;
            std::size_t waterfall_cells = 0;
            for (std::size_t i = 0; i < N; ++i) {
                heights[i] = bedrock[i] + soil[i];
                const float bm = std::clamp(1.0f - soil[i] / std::max(0.5f, init_soil * 0.55f), 0.0f, 1.0f);
                bedrock_mask[i] = bm;
                if (bm > 0.5f) ++exposed_bedrock_cells;
            }
            for (uint32_t y = 2; y + 2 < H; ++y) {
                for (uint32_t x = 2; x + 2 < W; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                    const float fl = flow_col ? (*flow_col)[idx] : 0.0f;
                    const float gx = (heights[idx + 1] - heights[idx - 1]) / (2.0f * cell_x);
                    const float gz = (heights[idx + W] - heights[idx - W]) / (2.0f * cell_z);
                    const float sl = std::sqrt(gx * gx + gz * gz);
                    if (sl > 0.42f && (fl > 1.15f || bedrock_mask[idx] > 0.72f)) {
                        waterfall_mask[idx] = std::clamp(sl * (fl > 0.5f ? 1.0f : 0.5f), 0.0f, 1.0f);
                        if (waterfall_mask[idx] > 0.55f) ++waterfall_cells;
                    }
                }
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
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            const uint32_t W = in_hf.width, H = in_hf.height;
            const std::size_t N = static_cast<std::size_t>(W) * H;
            const float cell_x = in_hf.cell_size_x(), cell_z = in_hf.cell_size_z();
            const uint32_t field_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "field_count", 26), 4, 120));
            const float pylon_sp = static_cast<float>(std::clamp(param_f64(node, "pylon_spacing_m", 105.0), 40.0, 250.0));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 7070));

            FloatColumnPtr urban_mask = in_hf.layer("urban_mask");
            FloatColumnPtr bldg_mask = in_hf.layer("building_mask");
            FloatColumnPtr road_mask = in_hf.layer("road_mask");
            FloatColumnPtr water_mask = in_hf.layer("water_mask");
            FloatColumnPtr wf_mask = in_hf.layer("waterfall_mask");

            auto city = inputs[0].city ? std::make_shared<CityLayout>(*inputs[0].city) : std::make_shared<CityLayout>();
            std::vector<float> heights = *hcol;
            std::vector<float> crop_mask(N, 0.0f); // Encodes crop_type/5.0 for terrain shader patchwork!

            auto sample_grid = [&](const std::vector<float>* col, float wx, float wz) -> float {
                if (!col || col->size() != N) return 0.0f;
                const uint32_t gx = static_cast<uint32_t>(std::clamp(wx / in_hf.world_size_x, 0.0f, 1.0f) * static_cast<float>(W - 1u));
                const uint32_t gy = static_cast<uint32_t>(std::clamp(wz / in_hf.world_size_z, 0.0f, 1.0f) * static_cast<float>(H - 1u));
                return (*col)[static_cast<std::size_t>(gy) * W + gx];
            };
            auto slope_at = [&](float wx, float wz) -> float {
                const uint32_t gx = static_cast<uint32_t>(std::clamp(wx / in_hf.world_size_x, 0.0f, 1.0f) * static_cast<float>(W - 1u));
                const uint32_t gy = static_cast<uint32_t>(std::clamp(wz / in_hf.world_size_z, 0.0f, 1.0f) * static_cast<float>(H - 1u));
                const uint32_t x0 = gx > 0 ? gx - 1 : gx, x1 = gx + 1 < W ? gx + 1 : gx;
                const uint32_t y0 = gy > 0 ? gy - 1 : gy, y1 = gy + 1 < H ? gy + 1 : gy;
                const float dx = (heights[static_cast<std::size_t>(gy) * W + x1] - heights[static_cast<std::size_t>(gy) * W + x0]) / (2.0f * cell_x);
                const float dz = (heights[static_cast<std::size_t>(y1) * W + gx] - heights[static_cast<std::size_t>(y0) * W + gx]) / (2.0f * cell_z);
                return std::sqrt(dx * dx + dz * dz);
            };

            // 1. Place Peri-Urban Agricultural Parcels (Golden Wheat, Ploughed Loam, Pasture & Slope Terraced Vineyards!)
            const float cx_mid = in_hf.world_size_x * 0.5f, cz_mid = in_hf.world_size_z * 0.5f;
            city->agricultural_fields.clear();
            for (uint32_t i = 0; i < field_n * 3u && city->agricultural_fields.size() < field_n; ++i) {
                const float ang = hash_unit_f32(seed, i, 1u) * 6.2831853f;
                const float rad = 260.0f + hash_unit_f32(seed, i, 2u) * (std::min(in_hf.world_size_x, in_hf.world_size_z) * 0.46f - 260.0f);
                const float fx = cx_mid + std::cos(ang) * rad;
                const float fz = cz_mid + std::sin(ang) * rad;
                if (fx < 55.0f || fx > in_hf.world_size_x - 55.0f || fz < 55.0f || fz > in_hf.world_size_z - 55.0f) continue;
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
                const int32_t x0 = std::max(0, static_cast<int32_t>(std::floor((fx - max_r) / cell_x)));
                const int32_t x1 = std::min(static_cast<int32_t>(W) - 1, static_cast<int32_t>(std::ceil((fx + max_r) / cell_x)));
                const int32_t z0 = std::max(0, static_cast<int32_t>(std::floor((fz - max_r) / cell_z)));
                const int32_t z1 = std::min(static_cast<int32_t>(H) - 1, static_cast<int32_t>(std::ceil((fz + max_r) / cell_z)));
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
            const float px_start = 48.0f, px_end = in_hf.world_size_x - 48.0f;
            const float pz_base = in_hf.world_size_z * 0.87f;
            const int n_pylons = std::max(4, static_cast<int>((px_end - px_start) / pylon_sp));
            for (int pi = 0; pi <= n_pylons; ++pi) {
                const float t = static_cast<float>(pi) / static_cast<float>(n_pylons);
                const float px = px_start + t * (px_end - px_start);
                const float pz = std::clamp(pz_base - std::sin(t * 3.14159f) * 58.0f, 36.0f, in_hf.world_size_z - 36.0f);
                if (sample_grid(water_mask.get(), px, pz) > 0.15f) continue;
                if (sample_grid(bldg_mask.get(), px, pz) > 0.15f) continue;
                const float py = sample_grid(&heights, px, pz);
                city->power_pylons.push_back({{px, py, pz}, 0.0f, 22.0f});
            }
            for (std::size_t i = 0; i < city->power_pylons.size(); ++i) {
                const std::size_t nxt = (i + 1 < city->power_pylons.size()) ? (i + 1) : (i > 0 ? i - 1 : 0);
                if (nxt != i) {
                    const Vec3f d = city->power_pylons[nxt].pos - city->power_pylons[i].pos;
                    city->power_pylons[i].yaw_rad = std::atan2(d.x, d.z);
                }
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
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 6. edit.paint_zone_mask (Interactive Viewport / MCP Brush Painting for Zones, Parks, Water & Sculpting!)
    reg.register_op({
        "edit.paint_zone_mask",
        "Edit",
        "Applies interactive JSON brush strokes (Park, Downtown, Forest, Water, Raise, Lower) onto heightfield layers with smooth falloff for live Studio/MCP editing.",
        1,
        1,
        {
            {"strokes_json", "Brush Strokes JSON", "JSON array of {x, z, radius, zone, strength} strokes", std::string("[]")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "edit.paint_zone_mask requires a Heightfield on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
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
            const float cx = in_hf.cell_size_x(), cz = in_hf.cell_size_z();

            std::vector<float> heights = *hcol;
            std::vector<float> park_m = in_hf.layer("park_mask") ? *in_hf.layer("park_mask") : std::vector<float>(N, 0.0f);
            std::vector<float> urban_m = in_hf.layer("urban_mask") ? *in_hf.layer("urban_mask") : std::vector<float>(N, 0.0f);
            std::vector<float> water_m = in_hf.layer("water_mask") ? *in_hf.layer("water_mask") : std::vector<float>(N, 0.0f);

            std::size_t applied = 0;
            for (const auto& js : strokes) {
                if (!js.is_object()) continue;
                const float sx = js.value("x", in_hf.world_size_x * 0.5f);
                const float sz = js.value("z", in_hf.world_size_z * 0.5f);
                const float rad = std::clamp(js.value("radius", 36.0f), 4.0f, 300.0f);
                const float str = std::clamp(js.value("strength", 1.0f), 0.05f, 5.0f);
                const std::string zone = js.value("zone", std::string("Park"));

                const int32_t x0 = std::max(0, static_cast<int32_t>(std::floor((sx - rad) / cx)));
                const int32_t x1 = std::min(static_cast<int32_t>(W) - 1, static_cast<int32_t>(std::ceil((sx + rad) / cx)));
                const int32_t z0 = std::max(0, static_cast<int32_t>(std::floor((sz - rad) / cz)));
                const int32_t z1 = std::min(static_cast<int32_t>(H) - 1, static_cast<int32_t>(std::ceil((sz + rad) / cz)));
                for (int32_t gz = z0; gz <= z1; ++gz) {
                    const float wz = static_cast<float>(gz) * cz;
                    for (int32_t gx = x0; gx <= x1; ++gx) {
                        const float wx = static_cast<float>(gx) * cx;
                        const float d = std::sqrt((wx - sx) * (wx - sx) + (wz - sz) * (wz - sz));
                        if (d > rad) continue;
                        const float t = 1.0f - (d / rad);
                        const float fall = t * t * (3.0f - 2.0f * t);
                        const std::size_t idx = static_cast<std::size_t>(gz) * W + static_cast<std::size_t>(gx);
                        if (zone == "Park" || zone == "Forest") {
                            park_m[idx] = std::max(park_m[idx], std::min(1.0f, fall * str));
                            urban_m[idx] *= (1.0f - fall * 0.85f);
                        } else if (zone == "Downtown" || zone == "Historic") {
                            urban_m[idx] = std::max(urban_m[idx], std::min(1.0f, fall * str));
                            park_m[idx] *= (1.0f - fall * 0.85f);
                        } else if (zone == "Water") {
                            water_m[idx] = std::max(water_m[idx], std::min(1.0f, fall * str));
                            heights[idx] -= fall * 2.5f * str;
                        } else if (zone == "Raise") {
                            heights[idx] += fall * 8.0f * str;
                        } else if (zone == "Lower") {
                            heights[idx] -= fall * 8.0f * str;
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
