#include "sx/ops/world_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace sx::ops {

void register_road_operators(graph::OperatorRegistry& reg);
void register_hydrology_and_biome_operators(graph::OperatorRegistry& reg);

namespace {

constexpr float kTwoPi = 6.28318530718f;

// Fast O(1) 2D Spatial Hash Grid for Poisson-disk / biological competition exclusion.
class SpatialHash2D {
public:
    explicit SpatialHash2D(float cell_size) : inv_cell_(1.0f / std::max(0.25f, cell_size)) {}

    struct Entry {
        float x = 0.0f;
        float z = 0.0f;
        float radius = 1.0f;
        uint32_t stratum = 0;
    };

    bool has_conflict(float x, float z, float radius, uint32_t my_stratum) const {
        const int32_t cx = static_cast<int32_t>(std::floor(x * inv_cell_));
        const int32_t cz = static_cast<int32_t>(std::floor(z * inv_cell_));
        const int32_t span = std::max(1, static_cast<int32_t>(std::ceil(radius * inv_cell_)));

        for (int32_t dz = -span; dz <= span; ++dz) {
            for (int32_t dx = -span; dx <= span; ++dx) {
                const auto it = cells_.find(pack(cx + dx, cz + dz));
                if (it == cells_.end()) continue;
                for (const auto& e : it->second) {
                    // Stratum interaction: shrubs can grow beneath outer canopy (0.45x), but not inside trunks.
                    float min_d = radius + e.radius;
                    if (my_stratum > e.stratum) {
                        min_d = radius + e.radius * 0.40f;
                    }
                    const float rx = x - e.x;
                    const float rz = z - e.z;
                    if (rx * rx + rz * rz < min_d * min_d) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    bool near_canopy(float x, float z, float search_r) const {
        const int32_t cx = static_cast<int32_t>(std::floor(x * inv_cell_));
        const int32_t cz = static_cast<int32_t>(std::floor(z * inv_cell_));
        const int32_t span = std::max(1, static_cast<int32_t>(std::ceil(search_r * inv_cell_)));
        const float r2 = search_r * search_r;
        for (int32_t dz = -span; dz <= span; ++dz) {
            for (int32_t dx = -span; dx <= span; ++dx) {
                const auto it = cells_.find(pack(cx + dx, cz + dz));
                if (it == cells_.end()) continue;
                for (const auto& e : it->second) {
                    if (e.stratum != 0u) continue;
                    const float rx = x - e.x;
                    const float rz = z - e.z;
                    if (rx * rx + rz * rz <= r2) return true;
                }
            }
        }
        return false;
    }

    void insert(float x, float z, float radius, uint32_t stratum) {
        const int32_t cx = static_cast<int32_t>(std::floor(x * inv_cell_));
        const int32_t cz = static_cast<int32_t>(std::floor(z * inv_cell_));
        cells_[pack(cx, cz)].push_back({x, z, radius, stratum});
    }

private:
    static uint64_t pack(int32_t x, int32_t z) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(z));
    }

    float inv_cell_ = 1.0f;
    std::unordered_map<uint64_t, std::vector<Entry>> cells_;
};

} // namespace

void register_world_operators(graph::OperatorRegistry& registry) {
    register_road_operators(registry);
    register_hydrology_and_biome_operators(registry);

    using namespace graph;

    // 4. foliage.ecosystem (Multi-Strata Biological Competition + Road Exclusion)
    registry.register_op({
        "foliage.ecosystem",
        "Foliage",
        "Generates a multi-strata ecological foliage & rock InstanceSet (canopy -> shrubs -> ground/rocks) respecting roads, slope, and moisture.",
        1,
        1,
        {
            {"seed", "Seed", "Deterministic RNG seed", int64_t{777}},
            {"canopy_candidates", "Canopy Candidates", "Candidate attempts for stratum 0 canopy trees", int64_t{12000}},
            {"shrub_candidates", "Shrub Candidates", "Candidate attempts for stratum 1 understory shrubs", int64_t{20000}},
            {"ground_candidates", "Ground/Rock Candidates", "Candidate attempts for stratum 2 grass/rocks", int64_t{30000}},
            {"road_setback_m", "Road Setback (m)", "Minimum clearance outside road edges", 4.5},
            {"tree_min_radius_m", "Tree Spacing Radius (m)", "Biological competition radius for canopy trees", 6.5},
            {"treeline_height_m", "Treeline Altitude (m)", "Maximum elevation for trees", 125.0},
            {"max_tree_slope_deg", "Max Tree Slope (deg)", "Maximum terrain slope for trees", 30.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "foliage.ecosystem requires a heightfield on input 0";
                return res;
            }

            const auto& hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            FloatColumnPtr slope_col;
            if (hf.hybrid_layer("slope")) {
                slope_col = resolve_heightfield_cpu(hf, "slope", ctx, &res.pcie_download_bytes);
            }
            FloatColumnPtr flow_col;
            if (hf.hybrid_layer("flow")) {
                flow_col = resolve_heightfield_cpu(hf, "flow", ctx, &res.pcie_download_bytes);
            }
            FloatColumnPtr road_mask_col = hf.layer("road_mask");
            FloatColumnPtr road_dist_col = hf.layer("road_dist");
            FloatColumnPtr bldg_mask_col = hf.layer("building_mask");
            FloatColumnPtr water_mask_col = hf.layer("water_mask");
            FloatColumnPtr urban_mask_col = hf.layer("urban_mask");
            FloatColumnPtr park_mask_col = hf.layer("park_mask");
            FloatColumnPtr talus_mask_col = hf.layer("talus_mask");
            FloatColumnPtr moist_col = hf.layer("moisture");

            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 777));
            const uint32_t canopy_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "canopy_candidates", 12000), 0, 500000));
            const uint32_t shrub_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "shrub_candidates", 20000), 0, 500000));
            const uint32_t ground_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "ground_candidates", 30000), 0, 1000000));
            const float road_setback = static_cast<float>(std::max(0.0, param_f64(node, "road_setback_m", 4.5)));
            const float tree_radius = static_cast<float>(std::max(1.5, param_f64(node, "tree_min_radius_m", 6.5)));
            const float treeline = static_cast<float>(param_f64(node, "treeline_height_m", 125.0));
            const float max_tree_slope_norm = static_cast<float>(param_f64(node, "max_tree_slope_deg", 30.0)) / 90.0f;

            auto inst = std::make_shared<InstanceSet>();
            inst->prototypes = {
                {0, "AlpinePine", "canopy_tree", "", tree_radius, 0.85f, 1.35f, 0},
                {1, "ValleyOak", "canopy_tree", "", tree_radius * 1.15f, 0.80f, 1.25f, 0},
                {2, "UnderstoryShrub", "understory_shrub", "", 2.1f, 0.70f, 1.30f, 1},
                {3, "GrassTuft", "grass_tuft", "", 0.85f, 0.65f, 1.40f, 2},
                {4, "ScreeBoulder", "rock", "", 1.6f, 0.60f, 1.80f, 2},
            };

            const float cell_x = hf.cell_size_x();
            const float cell_z = hf.cell_size_z();

            auto sample_idx = [&](uint32_t gx, uint32_t gy) -> std::size_t {
                return static_cast<std::size_t>(gy) * hf.width + gx;
            };
            auto sample_h = [&](int32_t gx, int32_t gy) -> float {
                const uint32_t cx = static_cast<uint32_t>(std::clamp(gx, 0, static_cast<int32_t>(hf.width) - 1));
                const uint32_t cy = static_cast<uint32_t>(std::clamp(gy, 0, static_cast<int32_t>(hf.height) - 1));
                return (*hcol)[sample_idx(cx, cy)];
            };

            auto compute_normal_and_slope = [&](int32_t gx, int32_t gy, float& out_slope_norm) -> Vec3f {
                const float dx = (sample_h(gx + 1, gy) - sample_h(gx - 1, gy)) / std::max(1e-4f, 2.0f * cell_x);
                const float dz = (sample_h(gx, gy + 1) - sample_h(gx, gy - 1)) / std::max(1e-4f, 2.0f * cell_z);
                const Vec3f n = normalize({-dx, 1.0f, -dz});
                if (slope_col) {
                    out_slope_norm = (*slope_col)[sample_idx(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy))];
                } else {
                    out_slope_norm = std::acos(std::clamp(n.y, 0.0f, 1.0f)) / 1.5707963f;
                }
                return n;
            };

            auto is_blocked_by_road = [&](std::size_t idx, float extra_margin) -> bool {
                if (road_mask_col && (*road_mask_col)[idx] > 0.05f) return true;
                if (road_dist_col && (*road_dist_col)[idx] < extra_margin) return true;
                if (bldg_mask_col && (*bldg_mask_col)[idx] > 0.1f) return true;
                if (water_mask_col && (*water_mask_col)[idx] > 0.05f) return true;
                return false;
            };

            SpatialHash2D grid(std::max(2.0f, tree_radius));

            auto emit_instance = [&](float wx, float h, float wz, const Vec3f& n, uint32_t proto_id, float health, uint32_t i) {
                const auto& proto = inst->prototypes[proto_id];
                const float scale = proto.min_scale + (proto.max_scale - proto.min_scale) * hash_unit_f32(seed, i, 71u);
                const float yaw = hash_unit_f32(seed, i, 73u) * kTwoPi;
                inst->positions.push_back({wx, h, wz});
                inst->normals.push_back(n);
                inst->yaw_radians.push_back(yaw);
                inst->scales.push_back(scale);
                inst->prototype_ids.push_back(proto_id);
                inst->health.push_back(std::clamp(health, 0.0f, 1.0f));
                grid.insert(wx, wz, proto.footprint_radius * scale, proto.stratum);
            };

            // --- Stratum 0: Canopy Trees (Ecological Zonation: Urban Parks, Riparian Banks, Old-Growth Core vs Forest Edge!) ---
            for (uint32_t i = 0; i < canopy_n; ++i) {
                const float u = hash_unit_f32(seed, i, 11u);
                const float v = hash_unit_f32(seed, i, 13u);
                const uint32_t gx = static_cast<uint32_t>(u * static_cast<float>(hf.width - 1u));
                const uint32_t gy = static_cast<uint32_t>(v * static_cast<float>(hf.height - 1u));
                const std::size_t idx = sample_idx(gx, gy);

                if (is_blocked_by_road(idx, road_setback)) continue;

                const bool in_park = (park_mask_col && (*park_mask_col)[idx] > 0.35f);
                const bool in_paved_urban = (!in_park && urban_mask_col && (*urban_mask_col)[idx] > 0.55f);
                // Keep paved downtown/historic urban stone blocks clean of wild forest pines!
                if (in_paved_urban) continue;
                // Exclude tall trees from rocky cliff talus scree aprons!
                if (talus_mask_col && (*talus_mask_col)[idx] > 0.55f) continue;

                const float h = (*hcol)[idx];
                if (!in_park && (h > treeline || h < 5.0f)) continue;

                const float moist = moist_col ? (*moist_col)[idx] : (flow_col ? std::clamp((*flow_col)[idx] * 0.45f, 0.0f, 1.0f) : 0.4f);
                const bool is_riparian = (!in_park && moist > 0.62f);

                // Organic forest grove clumping (dense old-growth woodland patches + sunlit clearings)
                const float gx_n = u * 9.0f, gy_n = v * 9.0f;
                const float grove = 0.5f + 0.35f * std::sin(gx_n * 1.3f + std::cos(gy_n * 1.1f)) +
                                    0.25f * std::cos(gy_n * 1.9f - gx_n * 0.8f);
                if (!in_park && !is_riparian && hash_unit_f32(seed, i, 19u) > std::clamp(grove + 0.15f, 0.12f, 0.98f)) continue;

                float slope_n = 0.0f;
                const Vec3f n = compute_normal_and_slope(static_cast<int32_t>(gx), static_cast<int32_t>(gy), slope_n);
                if (slope_n > max_tree_slope_norm) continue;

                const float suitability = in_park ? 0.92f
                                        : ((1.0f - slope_n / std::max(1e-3f, max_tree_slope_norm)) * 0.65f + moist * 0.35f);
                if (hash_unit_f32(seed, i, 17u) > suitability) continue;

                const float wx = u * hf.world_size_x;
                const float wz = v * hf.world_size_z;
                // Species zonation: Urban Parks & Riparian banks -> lush ValleyOak (1); High altitude -> AlpinePine (0)
                const uint32_t proto_id = (in_park || is_riparian || h <= treeline * 0.62f) ? 1u : 0u;
                const float r = inst->prototypes[proto_id].footprint_radius * (in_park ? 1.25f : 1.0f);
                if (grid.has_conflict(wx, wz, r, 0u)) continue;

                emit_instance(wx, h, wz, n, proto_id, 0.5f + 0.5f * suitability, i);
            }

            // --- Stratum 1: Understory Shrubs (boosted near canopy edges & moisture) ---
            for (uint32_t i = 0; i < shrub_n; ++i) {
                const uint32_t id = 1000000u + i;
                const float u = hash_unit_f32(seed, id, 21u);
                const float v = hash_unit_f32(seed, id, 23u);
                const uint32_t gx = static_cast<uint32_t>(u * static_cast<float>(hf.width - 1u));
                const uint32_t gy = static_cast<uint32_t>(v * static_cast<float>(hf.height - 1u));
                const std::size_t idx = sample_idx(gx, gy);

                if (is_blocked_by_road(idx, road_setback * 0.6f)) continue;
                const float h = (*hcol)[idx];
                if (h > treeline * 1.08f) continue;

                float slope_n = 0.0f;
                const Vec3f n = compute_normal_and_slope(static_cast<int32_t>(gx), static_cast<int32_t>(gy), slope_n);
                if (slope_n > max_tree_slope_norm * 1.2f) continue;

                const float wx = u * hf.world_size_x;
                const float wz = v * hf.world_size_z;
                const bool under_edge = grid.near_canopy(wx, wz, tree_radius * 2.2f);
                const float prob = under_edge ? 0.72f : 0.18f;
                if (hash_unit_f32(seed, id, 29u) > prob) continue;
                if (grid.has_conflict(wx, wz, inst->prototypes[2].footprint_radius, 1u)) continue;

                emit_instance(wx, h, wz, n, 2u, under_edge ? 0.85f : 0.55f, id);
            }

            // --- Stratum 2: Ground Cover Grass & Scree Boulders ---
            for (uint32_t i = 0; i < ground_n; ++i) {
                const uint32_t id = 2000000u + i;
                const float u = hash_unit_f32(seed, id, 31u);
                const float v = hash_unit_f32(seed, id, 37u);
                const uint32_t gx = static_cast<uint32_t>(u * static_cast<float>(hf.width - 1u));
                const uint32_t gy = static_cast<uint32_t>(v * static_cast<float>(hf.height - 1u));
                const std::size_t idx = sample_idx(gx, gy);

                if (is_blocked_by_road(idx, road_setback * 0.25f)) continue;

                const float h = (*hcol)[idx];
                float slope_n = 0.0f;
                const Vec3f n = compute_normal_and_slope(static_cast<int32_t>(gx), static_cast<int32_t>(gy), slope_n);
                const float wx = u * hf.world_size_x;
                const float wz = v * hf.world_size_z;

                // Steep slopes & cliff talus aprons get ScreeBoulders; gentle slopes get GrassTufts.
                const bool on_talus = (talus_mask_col && (*talus_mask_col)[idx] > 0.30f);
                const bool is_rock = on_talus || (slope_n > max_tree_slope_norm * 0.85f);
                const uint32_t proto_id = is_rock ? 4u : 3u;
                const float prob = is_rock ? std::min(0.92f, slope_n * 1.4f + (on_talus ? 0.45f : 0.0f)) : 0.45f;
                if (hash_unit_f32(seed, id, 41u) > prob) continue;
                if (grid.has_conflict(wx, wz, inst->prototypes[proto_id].footprint_radius, 2u)) continue;

                emit_instance(wx, h, wz, n, proto_id, 0.7f, id);
            }

            // Mirror InstanceSet into PointCloud so generic point ops & Spreadsheet inspect it seamlessly.
            auto pc = std::make_shared<PointCloud>();
            pc->positions = std::make_shared<std::vector<Vec3f>>(inst->positions);
            pc->normals = std::make_shared<std::vector<Vec3f>>(inst->normals);
            pc->pscale = std::make_shared<std::vector<float>>(inst->scales);
            auto pids = std::make_shared<std::vector<uint32_t>>(inst->count());
            for (std::size_t i = 0; i < inst->count(); ++i) (*pids)[i] = static_cast<uint32_t>(i);
            pc->ids = pids;
            pc->residency = BufferResidency::CpuOnly;

            res.output = inputs[0];
            res.output.instances = std::move(inst);
            res.output.points = std::move(pc);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
