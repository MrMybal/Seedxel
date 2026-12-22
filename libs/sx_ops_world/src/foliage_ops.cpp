#include "foliage_sites.hpp"
#include "sx/core/parallel.hpp"
#include "sx/ops/world_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace sx::ops {

void register_road_operators(graph::OperatorRegistry& reg);
void register_hydrology_and_biome_operators(graph::OperatorRegistry& reg);

namespace {

using world_detail::param_f32;
using world_detail::param_seed;

constexpr float kTwoPi = 6.28318530718f;

} // namespace

void register_world_operators(graph::OperatorRegistry& registry) {
    register_road_operators(registry);
    register_hydrology_and_biome_operators(registry);
    foliage::register_forest_operator(registry);

    using namespace graph;

    // foliage.ecosystem (Multi-Strata Biological Competition + Road, Building and Water Exclusion)
    registry.register_op({
        "foliage.ecosystem",
        "Foliage",
        "Scatters a multi-strata ecosystem (canopy -> shrubs -> grass / rocks) as instances with tree meshes, by slope, moisture and "
        "altitude, clear of roads, buildings and water. Replaces upstream plants and keeps the other instances.",
        1,
        1,
        {
            {"seed", "Seed", "Deterministic RNG seed", int64_t{777}},
            {"canopy_candidates", "Canopy Candidates", "Candidate attempts for stratum 0 canopy trees (per 1024 x 1024 m when scaled with the area)", int64_t{12000}},
            {"shrub_candidates", "Shrub Candidates", "Candidate attempts for stratum 1 understory shrubs (same reference area)", int64_t{20000}},
            {"ground_candidates", "Ground/Rock Candidates", "Candidate attempts for stratum 2 grass/rocks (same reference area)", int64_t{30000}},
            {"road_setback_m", "Road Setback (m)", "Minimum clearance outside road edges", 4.5},
            {"tree_min_radius_m", "Tree Spacing Radius (m)", "Biological competition radius for canopy trees", 6.5},
            {"treeline_height_m", "Treeline Altitude (m)", "Maximum elevation for trees", 125.0},
            {"max_tree_slope_deg", "Max Tree Slope (deg)", "Maximum terrain slope for trees", 30.0},
            {"building_clearance_m", "Building Clearance (m)", "Minimum distance between a trunk and a building footprint", 3.0},
            {"water_clearance_m", "Water Clearance (m)", "Minimum distance between a trunk and the shore", 1.5},
            {"density", "Density", "Multiplier on every candidate count", 1.0},
            {"scale_with_area", "Scale With Area", "Give worlds larger than 1024 x 1024 m proportionally more candidates", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty()) {
                res.error = "foliage.ecosystem requires a heightfield on input 0";
                return res;
            }
            const uint32_t seed = param_seed(node, "seed", 777);
            const float tree_radius = param_f32(node, "tree_min_radius_m", 6.5, 1.5, 200.0);
            const float treeline = param_f32(node, "treeline_height_m", 125.0, -1.0e6, 1.0e6);
            const float max_tree_slope = param_f32(node, "max_tree_slope_deg", 30.0, 0.0, 90.0) / 90.0f;
            const float density = param_f32(node, "density", 1.0, 0.0, 10.0);
            const bool scale_area = param_bool(node, "scale_with_area", true);
            foliage::Clearance clearance;
            clearance.road_m = param_f32(node, "road_setback_m", 4.5, 0.0, 500.0);
            clearance.trail_m = std::min(1.0f, clearance.road_m);
            clearance.building_m = param_f32(node, "building_clearance_m", 3.0, 0.0, 200.0);
            clearance.water_m = param_f32(node, "water_clearance_m", 1.5, 0.0, 200.0);

            foliage::SiteMap site;
            if (!site.init(inputs[0], inputs[0].curves.get(), "foliage.ecosystem", ctx, res, clearance)) return res;

            const std::size_t canopy_n = foliage::scaled_candidates(
                static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "canopy_candidates", 12000), 0, 500000)), site, scale_area, density, 2000000u);
            foliage::ScatterSettings scatter;
            scatter.seed = seed;
            scatter.shrub_candidates = foliage::scaled_candidates(
                static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "shrub_candidates", 20000), 0, 500000)), site, scale_area, density, 2000000u);
            scatter.ground_candidates = foliage::scaled_candidates(
                static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "ground_candidates", 30000), 0, 1000000)), site, scale_area, density, 4000000u);
            scatter.clearance = clearance;
            scatter.tree_radius = tree_radius;
            scatter.shrub_max_height = treeline * 1.08f;
            scatter.max_tree_slope = max_tree_slope;

            auto inst = std::make_shared<InstanceSet>();
            const auto trees = foliage::tree_meshes({{"pine", 11.0f, 3.0f, 11u}, {"oak", 10.5f, 4.6f, 12u}, {"bush", 1.8f, 1.2f, 13u}});
            inst->prototypes = {
                {0, "AlpinePine", "canopy_tree", "", tree_radius, 0.85f, 1.35f, 0, trees[0]},
                {1, "ValleyOak", "canopy_tree", "", tree_radius * 1.15f, 0.80f, 1.25f, 0, trees[1]},
                {2, "UnderstoryShrub", "understory_shrub", "", 2.1f, 0.70f, 1.30f, 1, trees[2]},
                {3, "GrassTuft", "grass_tuft", "", 0.85f, 0.65f, 1.40f, 2, foliage::grass_mesh()},
                {4, "ScreeBoulder", "rock", "", 1.6f, 0.60f, 1.80f, 2, foliage::rock_mesh()},
            };

            // Without the offset every seed grew its dense groves and clearings at the same places.
            const float grove_ox = hash_unit_f32(seed, 0u, 83u) * 64.0f;
            const float grove_oz = hash_unit_f32(seed, 0u, 89u) * 64.0f;

            // --- Stratum 0: parks, riparian banks, old-growth groves ---
            // Sites are judged in parallel; the competition for space is then settled in candidate order.
            struct Tree {
                Vec3f p{};
                Vec3f n{};
                float suitability = 0.0f; // 0 = rejected
                float scale = 1.0f;
                float radius = 1.0f;
                uint32_t proto = 0;
            };
            std::vector<Tree> trees_found(canopy_n);
            parallel_for(0, canopy_n, 2048, [&](std::size_t begin, std::size_t end) {
                for (std::size_t k = begin; k < end; ++k) {
                    const uint32_t i = static_cast<uint32_t>(k);
                    const float u = hash_unit_f32(seed, i, 11u);
                    const float v = hash_unit_f32(seed, i, 13u);
                    const float wx = u * site.world_x();
                    const float wz = v * site.world_z();

                    const bool in_park = site.mask(site.park_mask, wx, wz, 0.0f) > 0.35f;
                    if (!in_park && site.mask(site.urban_mask, wx, wz, 0.0f) > 0.55f) continue; // Paved city blocks
                    if (site.mask(site.talus_mask, wx, wz, 0.0f) > 0.55f) continue;

                    const float h = site.height(wx, wz);
                    if (!std::isfinite(h) || (!in_park && h > treeline)) continue;

                    const float moist = site.moisture ? site.mask(site.moisture, wx, wz, 0.0f)
                                                      : (site.flow ? std::clamp(site.mask(site.flow, wx, wz, 0.0f) * 0.45f, 0.0f, 1.0f) : 0.4f);
                    const bool is_riparian = (!in_park && moist > 0.62f);

                    // Dense old-growth patches and sunlit clearings
                    const float gx_n = u * 9.0f + grove_ox, gy_n = v * 9.0f + grove_oz;
                    const float grove = 0.5f + 0.35f * std::sin(gx_n * 1.3f + std::cos(gy_n * 1.1f)) +
                                        0.25f * std::cos(gy_n * 1.9f - gx_n * 0.8f);
                    if (!in_park && !is_riparian && hash_unit_f32(seed, i, 19u) > std::clamp(grove + 0.15f, 0.12f, 0.98f)) continue;

                    float slope_n = 0.0f;
                    const Vec3f n = site.normal(wx, wz, slope_n);
                    if (!(slope_n <= max_tree_slope)) continue; // Also rejects a NaN slope

                    const float suitability = in_park ? 0.92f
                                            : ((1.0f - slope_n / std::max(1e-3f, max_tree_slope)) * 0.65f + moist * 0.35f);
                    if (!(hash_unit_f32(seed, i, 17u) <= suitability)) continue;
                    if (!site.is_free(wx, wz, clearance)) continue;

                    Tree& t = trees_found[k];
                    t.p = {wx, h, wz};
                    t.n = n;
                    // Parks and valleys grow oaks, high ground grows pines.
                    t.proto = (in_park || is_riparian || h <= treeline * 0.62f) ? 1u : 0u;
                    const InstancePrototype& proto = inst->prototypes[t.proto];
                    t.scale = proto.min_scale + (proto.max_scale - proto.min_scale) * hash_unit_f32(seed, i, 71u);
                    // Park trees are specimen trees with a wider crown.
                    t.radius = proto.footprint_radius * t.scale * (in_park ? 1.25f : 1.0f);
                    t.suitability = std::max(1.0e-6f, suitability);
                }
            });
            foliage::StratumGrid canopy(site.world_x(), site.world_z(), tree_radius);
            for (std::size_t k = 0; k < canopy_n; ++k) {
                const Tree& t = trees_found[k];
                if (t.suitability <= 0.0f || canopy.has_conflict(t.p.x, t.p.z, t.radius, 1.0f)) continue;
                canopy.insert(t.p.x, t.p.z, t.radius);
                const InstancePrototype& proto = inst->prototypes[t.proto];
                inst->positions.push_back(t.p);
                inst->normals.push_back(t.n);
                inst->yaw_radians.push_back(hash_unit_f32(seed, static_cast<uint32_t>(k), 73u) * kTwoPi);
                inst->scales.push_back(t.scale);
                inst->prototype_ids.push_back(t.proto);
                inst->health.push_back(std::clamp(0.5f + 0.5f * t.suitability, 0.0f, 1.0f));
                inst->ages_years.push_back(25.0f + 95.0f * (t.scale - proto.min_scale) / (proto.max_scale - proto.min_scale));
            }

            foliage::scatter_undergrowth(site, canopy, scatter, *inst);
            inst->ages_years.resize(inst->count(), 0.0f);
            if (inputs[0].instances) foliage::append_non_foliage(*inputs[0].instances, *inst);

            res.output = inputs[0];
            res.output.points = foliage::mirror_points(*inst);
            res.output.instances = std::move(inst);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
