#include "sx/ops/city_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sx::ops {

void register_micro_detail_operators(graph::OperatorRegistry& reg) {
    using namespace graph;

    // 4. details.micro_scatter_cm (Centimeter-Scale Storytelling: Wind-Swept Leaves at Curbs/Walls, Puddles, Clutter)
    reg.register_op({
        "details.micro_scatter_cm",
        "MicroDetails",
        "Generates centimeter-scale micro-details causally from prior layers: wind-swept fallen leaves trapped against curbs & walls, puddles in concave basins, curb weeds, pebbles, and urban litter.",
        1,
        1,
        {
            {"seed", "Seed", "Deterministic RNG seed", int64_t{9090}},
            {"wind_dir_deg", "Wind Direction (deg)", "Prevailing wind heading in degrees", 35.0},
            {"wind_strength", "Wind Drift (m)", "Average downwind leaf drift distance in meters", 12.0},
            {"leaves_per_tree", "Leaves per Deciduous Tree", "Fallen leaf cluster samples emitted per oak/broadleaf tree", int64_t{10}},
            {"max_puddles", "Max Puddles", "Maximum rain puddle candidates in flat concave pockets", int64_t{400}},
            {"max_urban_clutter", "Max Urban Micro-Props", "Curb weeds, pebbles, and litter near benches/bins", int64_t{2500}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "details.micro_scatter_cm requires a Heightfield on input 0";
                return res;
            }

            const auto& hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            FloatColumnPtr slope_col;
            if (hf.hybrid_layer("slope")) slope_col = resolve_heightfield_cpu(hf, "slope", ctx, &res.pcie_download_bytes);
            FloatColumnPtr curv_col;
            if (hf.hybrid_layer("curvature")) curv_col = resolve_heightfield_cpu(hf, "curvature", ctx, &res.pcie_download_bytes);
            FloatColumnPtr road_mask = hf.layer("road_mask");
            FloatColumnPtr road_dist = hf.layer("road_dist");
            FloatColumnPtr bldg_mask = hf.layer("building_mask");

            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 9090));
            const float wind_rad = static_cast<float>(param_f64(node, "wind_dir_deg", 35.0)) * 3.14159265f / 180.0f;
            const float wind_dx = std::cos(wind_rad);
            const float wind_dz = std::sin(wind_rad);
            const float wind_drift = static_cast<float>(std::clamp(param_f64(node, "wind_strength", 12.0), 0.0, 50.0));
            const uint32_t leaves_per_tree = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "leaves_per_tree", 10), 0, 50));
            const uint32_t max_puddles = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "max_puddles", 400), 0, 10000));
            const uint32_t max_clutter = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "max_urban_clutter", 2500), 0, 50000));

            auto details = std::make_shared<MicroDetailSet>();
            std::vector<float> leaf_density(static_cast<std::size_t>(hf.width) * hf.height, 0.0f);

            auto world_to_idx = [&](float wx, float wz, uint32_t& gx, uint32_t& gy) -> std::size_t {
                const float u = std::clamp(wx / std::max(1e-4f, hf.world_size_x), 0.0f, 1.0f);
                const float v = std::clamp(wz / std::max(1e-4f, hf.world_size_z), 0.0f, 1.0f);
                gx = static_cast<uint32_t>(u * static_cast<float>(hf.width - 1u));
                gy = static_cast<uint32_t>(v * static_cast<float>(hf.height - 1u));
                return static_cast<std::size_t>(gy) * hf.width + gx;
            };

            auto emit = [&](float wx, float wz, MicroDetailKind kind, float scale_cm, float accum, uint32_t salt) {
                uint32_t gx = 0, gy = 0;
                const std::size_t idx = world_to_idx(wx, wz, gx, gy);
                if (bldg_mask && (*bldg_mask)[idx] > 0.5f) return; // Never place outdoor debris inside building footprints
                const float y = (*hcol)[idx] + 0.02f;
                details->positions.push_back({wx, y, wz});
                details->normals.push_back({0.0f, 1.0f, 0.0f});
                details->yaw_radians.push_back(hash_unit_f32(seed, salt, 7u) * 6.2831853f);
                details->scales_cm.push_back(scale_cm);
                details->kinds.push_back(kind);
                details->accumulation_weight.push_back(accum);
                if (kind == MicroDetailKind::FallenLeaf) {
                    leaf_density[idx] = std::min(1.0f, leaf_density[idx] + accum * 0.25f);
                }
            };

            // 1. Fallen Leaves: emitted from canopy trees, blown by wind, trapped at road curbs & building walls!
            if (inputs[0].instances && !inputs[0].instances->empty() && leaves_per_tree > 0) {
                const auto& inst = *inputs[0].instances;
                uint32_t leaf_salt = 1;
                for (std::size_t i = 0; i < inst.count(); ++i) {
                    const uint32_t pid = inst.prototype_ids[i];
                    if (pid > 1u) continue; // Only canopy trees drop leaves/needles

                    const Vec3f& tree = inst.positions[i];
                    for (uint32_t l = 0; l < leaves_per_tree; ++l) {
                        ++leaf_salt;
                        const float ang = hash_unit_f32(seed, leaf_salt, 1u) * 6.2831853f;
                        const float rad = 1.0f + hash_unit_f32(seed, leaf_salt, 2u) * 4.5f;
                        float lx = tree.x + std::cos(ang) * rad;
                        float lz = tree.z + std::sin(ang) * rad;

                        // March leaf downwind until it hits a curb (road_dist < 1.2m) or a building wall (trapped pocket!)
                        float accum = 0.35f;
                        const int steps = 8;
                        const float step_m = (wind_drift * (0.4f + 0.8f * hash_unit_f32(seed, leaf_salt, 3u))) / static_cast<float>(steps);
                        for (int s = 0; s < steps; ++s) {
                            const float nx = std::clamp(lx + wind_dx * step_m, 1.0f, hf.world_size_x - 1.0f);
                            const float nz = std::clamp(lz + wind_dz * step_m, 1.0f, hf.world_size_z - 1.0f);
                            uint32_t gx = 0, gy = 0;
                            const std::size_t nidx = world_to_idx(nx, nz, gx, gy);

                            // Trapped against building wall!
                            if (bldg_mask && (*bldg_mask)[nidx] > 0.5f) {
                                accum = 1.0f;
                                break;
                            }
                            lx = nx;
                            lz = nz;
                            // Trapped along curb gutter!
                            if (road_dist && (*road_dist)[nidx] < 1.5f && (!road_mask || (*road_mask)[nidx] < 0.85f)) {
                                accum = 0.95f;
                                break;
                            }
                        }

                        const float scale_cm = 4.0f + hash_unit_f32(seed, leaf_salt, 4u) * 9.0f; // 4..13 cm
                        emit(lx, lz, MicroDetailKind::FallenLeaf, scale_cm, accum, leaf_salt);
                    }
                }
            }

            // 2. Puddles in concave, flat low-slope depressions (curvature < -0.05 & slope < 0.12)
            for (uint32_t i = 0; i < max_puddles * 4u && details->count_by_kind(MicroDetailKind::Puddle) < max_puddles; ++i) {
                const uint32_t salt = 500000u + i;
                const float wx = hash_unit_f32(seed, salt, 1u) * hf.world_size_x;
                const float wz = hash_unit_f32(seed, salt, 2u) * hf.world_size_z;
                uint32_t gx = 0, gy = 0;
                const std::size_t idx = world_to_idx(wx, wz, gx, gy);
                const float sl = slope_col ? (*slope_col)[idx] : 0.05f;
                const float cv = curv_col ? (*curv_col)[idx] : -0.1f;
                if (sl < 0.14f && cv < -0.02f) {
                    emit(wx, wz, MicroDetailKind::Puddle, 45.0f + hash_unit_f32(seed, salt, 3u) * 140.0f, 0.8f, salt);
                }
            }

            // 3. Urban micro-clutter (litter near benches/bins, curb weeds at sidewalk crevices, pebbles)
            if (inputs[0].city) {
                uint32_t prop_salt = 800000u;
                for (const auto& prop : inputs[0].city->street_props) {
                    const int n_litter = (prop.kind == "trash_bin" || prop.kind == "bench") ? 6 : 2;
                    for (int k = 0; k < n_litter; ++k) {
                        ++prop_salt;
                        const float ang = hash_unit_f32(seed, prop_salt, 1u) * 6.2831853f;
                        const float d = 0.25f + hash_unit_f32(seed, prop_salt, 2u) * 2.2f;
                        emit(prop.world_pos.x + std::cos(ang) * d,
                             prop.world_pos.z + std::sin(ang) * d,
                             MicroDetailKind::UrbanTrash,
                             5.0f + hash_unit_f32(seed, prop_salt, 3u) * 18.0f,
                             0.75f,
                             prop_salt);
                    }
                }
            }

            // 4. Curb weeds & pebbles along road borders & slopes
            uint32_t clutter_placed = 0;
            for (uint32_t i = 0; i < max_clutter * 4u && clutter_placed < max_clutter; ++i) {
                const uint32_t salt = 1200000u + i;
                const float wx = hash_unit_f32(seed, salt, 1u) * hf.world_size_x;
                const float wz = hash_unit_f32(seed, salt, 2u) * hf.world_size_z;
                uint32_t gx = 0, gy = 0;
                const std::size_t idx = world_to_idx(wx, wz, gx, gy);

                if (road_dist && (*road_dist)[idx] < 1.2f && (!road_mask || (*road_mask)[idx] < 0.7f)) {
                    emit(wx, wz, MicroDetailKind::CurbWeed, 8.0f + hash_unit_f32(seed, salt, 3u) * 16.0f, 0.8f, salt);
                    ++clutter_placed;
                } else if (slope_col && (*slope_col)[idx] > 0.28f) {
                    emit(wx, wz, MicroDetailKind::Pebble, 3.0f + hash_unit_f32(seed, salt, 3u) * 12.0f, 0.6f, salt);
                    ++clutter_placed;
                }
            }

            auto out_hf = std::make_shared<Heightfield>(hf);
            out_hf->set_layer("leaf_density", std::move(leaf_density));

            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.micro_details = std::move(details);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
