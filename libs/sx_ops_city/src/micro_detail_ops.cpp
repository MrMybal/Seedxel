#include "sx/ops/city_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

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
            const std::size_t n_cells = static_cast<std::size_t>(hf.width) * hf.height;
            if (hf.width == 0u || hf.height == 0u || hcol->size() < n_cells) {
                res.error = "details.micro_scatter_cm requires a complete 'height' layer";
                return res;
            }

            FloatColumnPtr slope_col;
            if (hf.hybrid_layer("slope")) slope_col = resolve_heightfield_cpu(hf, "slope", ctx, &res.pcie_download_bytes);
            FloatColumnPtr curv_col;
            if (hf.hybrid_layer("curvature")) curv_col = resolve_heightfield_cpu(hf, "curvature", ctx, &res.pcie_download_bytes);
            FloatColumnPtr road_mask = hf.layer("road_mask");
            FloatColumnPtr road_dist = hf.layer("road_dist");
            FloatColumnPtr bldg_mask = hf.layer("building_mask");
            FloatColumnPtr water_mask = hf.layer("water_mask");
            // A layer of the wrong size is ignored instead of being read out of bounds.
            for (FloatColumnPtr* col : {&slope_col, &curv_col, &road_mask, &road_dist, &bldg_mask, &water_mask}) {
                if (*col && (*col)->size() < n_cells) col->reset();
            }
            // The ground of a destroyed building is open to the weather again; neighbours that stand keep their footprint.
            if (bldg_mask && inputs[0].city &&
                std::any_of(inputs[0].city->buildings.begin(), inputs[0].city->buildings.end(), [](const BuildingSpec& b) { return b.is_destroyed; })) {
                auto standing = std::make_shared<std::vector<float>>(*bldg_mask);
                auto for_footprint = [&](const BuildingSpec& b, float margin, auto&& fn) {
                    float lx0 = 0.0f, lx1 = 0.0f, lz0 = 0.0f, lz1 = 0.0f;
                    b.local_footprint_bounds(lx0, lx1, lz0, lz1);
                    const float cx = std::max(1e-4f, hf.cell_size_x()), cz = std::max(1e-4f, hf.cell_size_z());
                    const float reach = std::sqrt(std::max(lx0 * lx0, lx1 * lx1) + std::max(lz0 * lz0, lz1 * lz1)) + margin;
                    const float c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad);
                    const int32_t x0 = std::max(0, static_cast<int32_t>((b.center.x - reach) / cx));
                    const int32_t z0 = std::max(0, static_cast<int32_t>((b.center.z - reach) / cz));
                    const int32_t x1 = std::min(static_cast<int32_t>(hf.width) - 1, static_cast<int32_t>((b.center.x + reach) / cx) + 1);
                    const int32_t z1 = std::min(static_cast<int32_t>(hf.height) - 1, static_cast<int32_t>((b.center.z + reach) / cz) + 1);
                    for (int32_t gz = z0; gz <= z1; ++gz) {
                        for (int32_t gx = x0; gx <= x1; ++gx) {
                            const float dx = static_cast<float>(gx) * cx - b.center.x, dz = static_cast<float>(gz) * cz - b.center.z;
                            const float lx = dx * c + dz * s, lz = -dx * s + dz * c;
                            if (lx < lx0 - margin || lx > lx1 + margin || lz < lz0 - margin || lz > lz1 + margin) continue;
                            fn(static_cast<std::size_t>(gz) * hf.width + static_cast<std::size_t>(gx));
                        }
                    }
                };
                for (const auto& b : inputs[0].city->buildings) {
                    if (b.is_destroyed) for_footprint(b, 0.75f, [&](std::size_t i) { (*standing)[i] = 0.0f; });
                }
                for (const auto& b : inputs[0].city->buildings) {
                    if (!b.is_destroyed) for_footprint(b, 0.75f, [&](std::size_t i) { (*standing)[i] = (*bldg_mask)[i]; });
                }
                bldg_mask = std::move(standing);
            }

            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 9090));
            double wind_deg = param_f64(node, "wind_dir_deg", 35.0);
            if (!std::isfinite(wind_deg)) wind_deg = 35.0;
            const float wind_rad = static_cast<float>(std::fmod(wind_deg, 360.0) * 3.14159265358979323846 / 180.0);
            const float wind_dx = std::cos(wind_rad);
            const float wind_dz = std::sin(wind_rad);
            const double wind_in = param_f64(node, "wind_strength", 12.0);
            const float wind_drift = std::isfinite(wind_in) ? static_cast<float>(std::clamp(wind_in, 0.0, 50.0)) : 12.0f;
            const uint32_t leaves_per_tree = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "leaves_per_tree", 10), 0, 50));
            const uint32_t max_puddles = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "max_puddles", 400), 0, 10000));
            const uint32_t max_clutter = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "max_urban_clutter", 2500), 0, 50000));

            auto details = std::make_shared<MicroDetailSet>();
            std::vector<float> leaf_density(n_cells, 0.0f);

            auto world_to_idx = [&](float wx, float wz, uint32_t& gx, uint32_t& gy) -> std::size_t {
                const float u = std::clamp(wx / std::max(1e-4f, hf.world_size_x), 0.0f, 1.0f);
                const float v = std::clamp(wz / std::max(1e-4f, hf.world_size_z), 0.0f, 1.0f);
                gx = std::min(static_cast<uint32_t>(u * static_cast<float>(hf.width - 1u)), hf.width - 1u);
                gy = std::min(static_cast<uint32_t>(v * static_cast<float>(hf.height - 1u)), hf.height - 1u);
                return static_cast<std::size_t>(gy) * hf.width + gx;
            };

            // Returns false (nothing emitted) for invalid positions and for points inside building footprints.
            auto emit = [&](float wx, float wz, MicroDetailKind kind, float scale_cm, float accum, float yaw_unit) -> bool {
                if (!std::isfinite(wx) || !std::isfinite(wz)) return false;
                uint32_t gx = 0, gy = 0;
                const std::size_t idx = world_to_idx(wx, wz, gx, gy);
                if (bldg_mask && (*bldg_mask)[idx] > 0.5f) return false; // Never place outdoor debris inside building footprints
                const float y = (*hcol)[idx] + 0.02f;
                details->positions.push_back({wx, y, wz});
                details->normals.push_back({0.0f, 1.0f, 0.0f});
                details->yaw_radians.push_back(yaw_unit * 6.2831853f);
                details->scales_cm.push_back(scale_cm);
                details->kinds.push_back(kind);
                details->accumulation_weight.push_back(accum);
                if (kind == MicroDetailKind::FallenLeaf) {
                    leaf_density[idx] = std::min(1.0f, leaf_density[idx] + accum * 0.25f);
                }
                return true;
            };

            // Slope / curvature of the current height layer with the same definition as terrain.masks_gpu
            // (slope: 0 = flat .. 1 = vertical; curvature: convex > 0, concave < 0). Used when the upstream graph
            // carries no "slope" / "curvature" layer.
            const float cell_x = std::max(1e-4f, hf.cell_size_x());
            const float cell_z = std::max(1e-4f, hf.cell_size_z());
            auto height_at = [&](uint32_t gx, uint32_t gy) -> float {
                return (*hcol)[static_cast<std::size_t>(gy) * hf.width + gx];
            };
            auto local_slope_curvature = [&](uint32_t gx, uint32_t gy, float& out_slope, float& out_curv) {
                const uint32_t xl = gx > 0u ? gx - 1u : gx;
                const uint32_t xr = std::min(gx + 1u, hf.width - 1u);
                const uint32_t yd = gy > 0u ? gy - 1u : gy;
                const uint32_t yu = std::min(gy + 1u, hf.height - 1u);
                const float h_c = height_at(gx, gy);
                const float h_l = height_at(xl, gy), h_r = height_at(xr, gy);
                const float h_d = height_at(gx, yd), h_u = height_at(gx, yu);
                const float ddx = (h_r - h_l) / (2.0f * cell_x);
                const float ddz = (h_u - h_d) / (2.0f * cell_z);
                const float ny = 1.0f / std::sqrt(ddx * ddx + ddz * ddz + 1.0f);
                out_slope = std::clamp(std::acos(std::clamp(ny, 0.0f, 1.0f)) / 1.5707963f, 0.0f, 1.0f);
                const float lap = ((h_l + h_r + h_d + h_u) * 0.25f - h_c) / (0.5f * (cell_x + cell_z));
                out_curv = std::clamp(-lap * 1.5f, -1.0f, 1.0f);
            };

            // 1. Fallen Leaves: emitted from canopy trees, blown by wind, trapped at road curbs & building walls!
            if (inputs[0].instances && !inputs[0].instances->empty() && leaves_per_tree > 0) {
                const auto& inst = *inputs[0].instances;
                // Canopy trees are the prototypes of stratum 0 (shrubs, grass, rocks and modular building pieces
                // live in other strata). Instance sets without a prototype table use the legacy ids 0/1.
                auto is_canopy_tree = [&](uint32_t pid) -> bool {
                    if (inst.prototypes.empty()) return pid <= 1u;
                    if (pid < inst.prototypes.size() && inst.prototypes[pid].id == pid) return inst.prototypes[pid].stratum == 0u;
                    for (const auto& proto : inst.prototypes) {
                        if (proto.id == pid) return proto.stratum == 0u;
                    }
                    return false;
                };

                uint32_t leaf_salt = 1;
                const std::size_t inst_count = std::min(inst.positions.size(), inst.prototype_ids.size());
                for (std::size_t i = 0; i < inst_count; ++i) {
                    if (!is_canopy_tree(inst.prototype_ids[i])) continue; // Only canopy trees drop leaves/needles

                    const Vec3f& tree = inst.positions[i];
                    if (!std::isfinite(tree.x) || !std::isfinite(tree.z)) continue;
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
                            const float nx = std::clamp(lx + wind_dx * step_m, 1.0f, std::max(1.0f, hf.world_size_x - 1.0f));
                            const float nz = std::clamp(lz + wind_dz * step_m, 1.0f, std::max(1.0f, hf.world_size_z - 1.0f));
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
                        emit(lx, lz, MicroDetailKind::FallenLeaf, scale_cm, accum, hash_unit_f32(seed, leaf_salt, 7u));
                    }
                }
            }

            // Every category draws from its own hash salts (leaves 1-7, puddles 11-17, props 21-27, clutter 31-37),
            // so the streams never collide whatever the number of samples.

            // 2. Puddles in concave, flat low-slope depressions (curvature < -0.02 & slope < 0.14), never in open
            //    water and never in the middle of a carriageway.
            uint32_t puddles_placed = 0;
            for (uint32_t i = 0; i < max_puddles * 4u && puddles_placed < max_puddles; ++i) {
                const float wx = hash_unit_f32(seed, i, 11u) * hf.world_size_x;
                const float wz = hash_unit_f32(seed, i, 12u) * hf.world_size_z;
                uint32_t gx = 0, gy = 0;
                const std::size_t idx = world_to_idx(wx, wz, gx, gy);
                if (water_mask && (*water_mask)[idx] > 0.1f) continue;
                if (road_mask && (*road_mask)[idx] > 0.9f) continue;
                float sl = 0.0f, cv = 0.0f;
                if (!slope_col || !curv_col) local_slope_curvature(gx, gy, sl, cv);
                if (slope_col) sl = (*slope_col)[idx];
                if (curv_col) cv = (*curv_col)[idx];
                if (sl < 0.14f && cv < -0.02f) {
                    if (emit(wx, wz, MicroDetailKind::Puddle, 45.0f + hash_unit_f32(seed, i, 13u) * 140.0f, 0.8f,
                             hash_unit_f32(seed, i, 17u))) {
                        ++puddles_placed;
                    }
                }
            }

            // 3. Urban micro-clutter (litter near benches/bins, curb weeds at sidewalk crevices, pebbles)
            if (inputs[0].city) {
                uint32_t prop_salt = 0u;
                for (const auto& prop : inputs[0].city->street_props) {
                    const int n_litter = (prop.kind == "trash_bin" || prop.kind == "bench") ? 6 : 2;
                    for (int k = 0; k < n_litter; ++k) {
                        ++prop_salt;
                        const float ang = hash_unit_f32(seed, prop_salt, 21u) * 6.2831853f;
                        const float d = 0.25f + hash_unit_f32(seed, prop_salt, 22u) * 2.2f;
                        emit(prop.world_pos.x + std::cos(ang) * d,
                             prop.world_pos.z + std::sin(ang) * d,
                             MicroDetailKind::UrbanTrash,
                             5.0f + hash_unit_f32(seed, prop_salt, 23u) * 18.0f,
                             0.75f,
                             hash_unit_f32(seed, prop_salt, 27u));
                    }
                }
            }

            // 4. Curb weeds & pebbles along road borders & slopes
            uint32_t clutter_placed = 0;
            for (uint32_t i = 0; i < max_clutter * 4u && clutter_placed < max_clutter; ++i) {
                const float wx = hash_unit_f32(seed, i, 31u) * hf.world_size_x;
                const float wz = hash_unit_f32(seed, i, 32u) * hf.world_size_z;
                uint32_t gx = 0, gy = 0;
                const std::size_t idx = world_to_idx(wx, wz, gx, gy);
                if (water_mask && (*water_mask)[idx] > 0.1f) continue;

                if (road_dist && (*road_dist)[idx] < 1.2f && (!road_mask || (*road_mask)[idx] < 0.7f)) {
                    if (emit(wx, wz, MicroDetailKind::CurbWeed, 8.0f + hash_unit_f32(seed, i, 33u) * 16.0f, 0.8f,
                             hash_unit_f32(seed, i, 37u))) {
                        ++clutter_placed;
                    }
                } else {
                    float sl = 0.0f, cv = 0.0f;
                    if (slope_col) {
                        sl = (*slope_col)[idx];
                    } else {
                        local_slope_curvature(gx, gy, sl, cv);
                    }
                    if (sl > 0.28f &&
                        emit(wx, wz, MicroDetailKind::Pebble, 3.0f + hash_unit_f32(seed, i, 33u) * 12.0f, 0.6f,
                             hash_unit_f32(seed, i, 37u))) {
                        ++clutter_placed;
                    }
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
