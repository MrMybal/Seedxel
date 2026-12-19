#include "sx/ops/world_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace sx::ops {

void register_road_operators(graph::OperatorRegistry& reg);
void register_hydrology_and_biome_operators(graph::OperatorRegistry& reg);

namespace {

using world_detail::bilinear_grid;
using world_detail::optional_layer;
using world_detail::param_f32;
using world_detail::param_seed;
using world_detail::required_height;
using world_detail::safe_cell;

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
        const int32_t cx = cell_coord(x);
        const int32_t cz = cell_coord(z);
        // Two discs conflict when their centres are closer than radius + e.radius, so the scan has to reach as far
        // as this radius PLUS the largest radius stored so far. (Scanning only 'radius' missed neighbours whose own
        // radius reached past the scanned cells, e.g. wide park / oak crowns two cells away.)
        const int32_t span = scan_span(radius + max_radius_);

        for (int32_t dz = -span; dz <= span; ++dz) {
            for (int32_t dx = -span; dx <= span; ++dx) {
                const auto it = cells_.find(pack(cx + dx, cz + dz));
                if (it == cells_.end()) continue;
                for (const auto& e : it->second) {
                    // Stratum interaction: shrubs can grow beneath outer canopy (0.40x), but not inside trunks.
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
        const int32_t cx = cell_coord(x);
        const int32_t cz = cell_coord(z);
        const int32_t span = scan_span(search_r); // Centre-to-centre distance: no radius term needed here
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
        cells_[pack(cell_coord(x), cell_coord(z))].push_back({x, z, radius, stratum});
        if (radius > max_radius_) max_radius_ = radius;
    }

private:
    // Cell coordinate, kept far inside the int32 range so 'c + span' can never overflow.
    int32_t cell_coord(float v) const {
        const float c = std::floor(v * inv_cell_);
        return (c == c) ? static_cast<int32_t>(std::clamp(c, -1.0e9f, 1.0e9f)) : 0;
    }

    // Number of cells to scan on each side for a reach of 'reach_m' metres (bounded so a degenerate radius cannot
    // turn one query into millions of lookups).
    int32_t scan_span(float reach_m) const {
        const float cells = std::ceil(reach_m * inv_cell_);
        return (cells == cells) ? static_cast<int32_t>(std::clamp(cells, 1.0f, 64.0f)) : 1;
    }

    static uint64_t pack(int32_t x, int32_t z) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(z));
    }

    float inv_cell_ = 1.0f;
    float max_radius_ = 0.0f; // Largest radius inserted so far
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
            auto hcol = required_height(hf, ctx, res);
            if (!hcol) return res;
            if (!(std::isfinite(hf.world_size_x) && std::isfinite(hf.world_size_z) &&
                  hf.world_size_x > 0.0f && hf.world_size_z > 0.0f)) {
                res.error = "foliage.ecosystem requires a heightfield with a finite, positive world size";
                return res;
            }

            // Every layer goes through optional_layer(): it resolves GPU-resident layers (slope / flow, and any mask a
            // GPU operator may produce later) and guarantees the element count, so all of them can be indexed with
            // any cell index below width * height.
            FloatColumnPtr slope_col = optional_layer(hf, "slope", ctx, &res.pcie_download_bytes);
            FloatColumnPtr flow_col = optional_layer(hf, "flow", ctx, &res.pcie_download_bytes);
            FloatColumnPtr road_mask_col = optional_layer(hf, "road_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr road_dist_col = optional_layer(hf, "road_dist", ctx, &res.pcie_download_bytes);
            FloatColumnPtr bldg_mask_col = optional_layer(hf, "building_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr water_mask_col = optional_layer(hf, "water_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr urban_mask_col = optional_layer(hf, "urban_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr park_mask_col = optional_layer(hf, "park_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr talus_mask_col = optional_layer(hf, "talus_mask", ctx, &res.pcie_download_bytes);
            FloatColumnPtr moist_col = optional_layer(hf, "moisture", ctx, &res.pcie_download_bytes);

            const uint32_t seed = param_seed(node, "seed", 777);
            const uint32_t canopy_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "canopy_candidates", 12000), 0, 500000));
            const uint32_t shrub_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "shrub_candidates", 20000), 0, 500000));
            const uint32_t ground_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "ground_candidates", 30000), 0, 1000000));
            const float road_setback = param_f32(node, "road_setback_m", 4.5, 0.0, 500.0);
            const float tree_radius = param_f32(node, "tree_min_radius_m", 6.5, 1.5, 200.0);
            const float treeline = param_f32(node, "treeline_height_m", 125.0, -1.0e6, 1.0e6);
            const float max_tree_slope_norm = param_f32(node, "max_tree_slope_deg", 30.0, 0.0, 90.0) / 90.0f;

            auto inst = std::make_shared<InstanceSet>();
            inst->prototypes = {
                {0, "AlpinePine", "canopy_tree", "", tree_radius, 0.85f, 1.35f, 0},
                {1, "ValleyOak", "canopy_tree", "", tree_radius * 1.15f, 0.80f, 1.25f, 0},
                {2, "UnderstoryShrub", "understory_shrub", "", 2.1f, 0.70f, 1.30f, 1},
                {3, "GrassTuft", "grass_tuft", "", 0.85f, 0.65f, 1.40f, 2},
                {4, "ScreeBoulder", "rock", "", 1.6f, 0.60f, 1.80f, 2},
            };

            const uint32_t W = hf.width;
            const uint32_t H = hf.height;
            const float cell_x = safe_cell(hf.cell_size_x());
            const float cell_z = safe_cell(hf.cell_size_z());
            const float grid_max_x = static_cast<float>(W - 1u);
            const float grid_max_z = static_cast<float>(H - 1u);

            auto sample_idx = [&](uint32_t gx, uint32_t gy) -> std::size_t {
                return static_cast<std::size_t>(gy) * W + gx;
            };
            // Candidate (u, v) in [0, 1) -> the grid cell that contains it (masks are looked up on this cell).
            auto cell_of = [](float t, float grid_max, uint32_t count) -> uint32_t {
                return std::min(count - 1u, static_cast<uint32_t>(t * grid_max));
            };

            auto compute_normal_and_slope = [&](uint32_t gx, uint32_t gy, float& out_slope_norm) -> Vec3f {
                // Central difference over the real sample span: border cells only have a one-sided stencil, and
                // dividing that by 2 * cell halved their slope.
                const uint32_t xm = (gx > 0u) ? gx - 1u : gx, xp = (gx + 1u < W) ? gx + 1u : gx;
                const uint32_t ym = (gy > 0u) ? gy - 1u : gy, yp = (gy + 1u < H) ? gy + 1u : gy;
                const float dx = (xp > xm)
                    ? ((*hcol)[sample_idx(xp, gy)] - (*hcol)[sample_idx(xm, gy)]) / (static_cast<float>(xp - xm) * cell_x)
                    : 0.0f;
                const float dz = (yp > ym)
                    ? ((*hcol)[sample_idx(gx, yp)] - (*hcol)[sample_idx(gx, ym)]) / (static_cast<float>(yp - ym) * cell_z)
                    : 0.0f;
                const Vec3f n = normalize({-dx, 1.0f, -dz});
                if (slope_col) {
                    out_slope_norm = (*slope_col)[sample_idx(gx, gy)];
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

            // Per-instance scale (same stream as before). It is drawn BEFORE the competition test so the radius that
            // is tested is exactly the radius that gets stored.
            auto instance_scale = [&](uint32_t proto_id, uint32_t i) -> float {
                const auto& proto = inst->prototypes[proto_id];
                return proto.min_scale + (proto.max_scale - proto.min_scale) * hash_unit_f32(seed, i, 71u);
            };
            auto emit_instance = [&](float wx, float h, float wz, const Vec3f& n, uint32_t proto_id, float health,
                                     float scale, float radius, uint32_t i) {
                const auto& proto = inst->prototypes[proto_id];
                const float yaw = hash_unit_f32(seed, i, 73u) * kTwoPi;
                inst->positions.push_back({wx, h, wz});
                inst->normals.push_back(n);
                inst->yaw_radians.push_back(yaw);
                inst->scales.push_back(scale);
                inst->prototype_ids.push_back(proto_id);
                inst->health.push_back(std::clamp(health, 0.0f, 1.0f));
                grid.insert(wx, wz, radius, proto.stratum);
            };

            // Grove pattern offset: without it every seed grew its dense groves and clearings at the same places.
            const float grove_ox = hash_unit_f32(seed, 0u, 83u) * 64.0f;
            const float grove_oz = hash_unit_f32(seed, 0u, 89u) * 64.0f;

            // --- Stratum 0: Canopy Trees (Ecological Zonation: Urban Parks, Riparian Banks, Old-Growth Core vs Forest Edge!) ---
            for (uint32_t i = 0; i < canopy_n; ++i) {
                const float u = hash_unit_f32(seed, i, 11u);
                const float v = hash_unit_f32(seed, i, 13u);
                const uint32_t gx = cell_of(u, grid_max_x, W);
                const uint32_t gy = cell_of(v, grid_max_z, H);
                const std::size_t idx = sample_idx(gx, gy);

                if (is_blocked_by_road(idx, road_setback)) continue;

                const bool in_park = (park_mask_col && (*park_mask_col)[idx] > 0.35f);
                const bool in_paved_urban = (!in_park && urban_mask_col && (*urban_mask_col)[idx] > 0.55f);
                // Keep paved downtown/historic urban stone blocks clean of wild forest pines!
                if (in_paved_urban) continue;
                // Exclude tall trees from rocky cliff talus scree aprons!
                if (talus_mask_col && (*talus_mask_col)[idx] > 0.55f) continue;

                // Ground height at the instance's own position (bilinear). Reading the cell corner instead left
                // instances floating above / sunk into slopes by up to slope * cell size.
                const float h = bilinear_grid(*hcol, W, H, u * grid_max_x, v * grid_max_z);
                if (!std::isfinite(h)) continue;
                if (!in_park && (h > treeline || h < 5.0f)) continue;

                const float moist = moist_col ? (*moist_col)[idx] : (flow_col ? std::clamp((*flow_col)[idx] * 0.45f, 0.0f, 1.0f) : 0.4f);
                const bool is_riparian = (!in_park && moist > 0.62f);

                // Organic forest grove clumping (dense old-growth woodland patches + sunlit clearings)
                const float gx_n = u * 9.0f + grove_ox, gy_n = v * 9.0f + grove_oz;
                const float grove = 0.5f + 0.35f * std::sin(gx_n * 1.3f + std::cos(gy_n * 1.1f)) +
                                    0.25f * std::cos(gy_n * 1.9f - gx_n * 0.8f);
                if (!in_park && !is_riparian && hash_unit_f32(seed, i, 19u) > std::clamp(grove + 0.15f, 0.12f, 0.98f)) continue;

                float slope_n = 0.0f;
                const Vec3f n = compute_normal_and_slope(gx, gy, slope_n);
                if (!(slope_n <= max_tree_slope_norm)) continue; // Also rejects a NaN slope

                const float suitability = in_park ? 0.92f
                                        : ((1.0f - slope_n / std::max(1e-3f, max_tree_slope_norm)) * 0.65f + moist * 0.35f);
                if (!(hash_unit_f32(seed, i, 17u) <= suitability)) continue;

                const float wx = u * hf.world_size_x;
                const float wz = v * hf.world_size_z;
                // Species zonation: Urban Parks & Riparian banks -> lush ValleyOak (1); High altitude -> AlpinePine (0)
                const uint32_t proto_id = (in_park || is_riparian || h <= treeline * 0.62f) ? 1u : 0u;
                const float scale = instance_scale(proto_id, i);
                // Park trees are specimen trees with a wider crown: the same radius is tested and stored.
                const float r = inst->prototypes[proto_id].footprint_radius * scale * (in_park ? 1.25f : 1.0f);
                if (grid.has_conflict(wx, wz, r, 0u)) continue;

                emit_instance(wx, h, wz, n, proto_id, 0.5f + 0.5f * suitability, scale, r, i);
            }

            // --- Stratum 1: Understory Shrubs (boosted near canopy edges & moisture) ---
            for (uint32_t i = 0; i < shrub_n; ++i) {
                const uint32_t id = 1000000u + i;
                const float u = hash_unit_f32(seed, id, 21u);
                const float v = hash_unit_f32(seed, id, 23u);
                const uint32_t gx = cell_of(u, grid_max_x, W);
                const uint32_t gy = cell_of(v, grid_max_z, H);
                const std::size_t idx = sample_idx(gx, gy);

                if (is_blocked_by_road(idx, road_setback * 0.6f)) continue;
                const float h = bilinear_grid(*hcol, W, H, u * grid_max_x, v * grid_max_z);
                if (!std::isfinite(h)) continue;
                if (h > treeline * 1.08f) continue;

                float slope_n = 0.0f;
                const Vec3f n = compute_normal_and_slope(gx, gy, slope_n);
                if (!(slope_n <= max_tree_slope_norm * 1.2f)) continue;

                const float wx = u * hf.world_size_x;
                const float wz = v * hf.world_size_z;
                const bool under_edge = grid.near_canopy(wx, wz, tree_radius * 2.2f);
                const float prob = under_edge ? 0.72f : 0.18f;
                if (hash_unit_f32(seed, id, 29u) > prob) continue;
                const float scale = instance_scale(2u, id);
                const float r = inst->prototypes[2].footprint_radius * scale;
                if (grid.has_conflict(wx, wz, r, 1u)) continue;

                emit_instance(wx, h, wz, n, 2u, under_edge ? 0.85f : 0.55f, scale, r, id);
            }

            // --- Stratum 2: Ground Cover Grass & Scree Boulders ---
            for (uint32_t i = 0; i < ground_n; ++i) {
                const uint32_t id = 2000000u + i;
                const float u = hash_unit_f32(seed, id, 31u);
                const float v = hash_unit_f32(seed, id, 37u);
                const uint32_t gx = cell_of(u, grid_max_x, W);
                const uint32_t gy = cell_of(v, grid_max_z, H);
                const std::size_t idx = sample_idx(gx, gy);

                if (is_blocked_by_road(idx, road_setback * 0.25f)) continue;

                const float h = bilinear_grid(*hcol, W, H, u * grid_max_x, v * grid_max_z);
                if (!std::isfinite(h)) continue;
                float slope_n = 0.0f;
                const Vec3f n = compute_normal_and_slope(gx, gy, slope_n);
                if (!std::isfinite(slope_n)) continue;
                const float wx = u * hf.world_size_x;
                const float wz = v * hf.world_size_z;

                // Steep slopes & cliff talus aprons get ScreeBoulders; gentle slopes get GrassTufts.
                const bool on_talus = (talus_mask_col && (*talus_mask_col)[idx] > 0.30f);
                const bool is_rock = on_talus || (slope_n > max_tree_slope_norm * 0.85f);
                const uint32_t proto_id = is_rock ? 4u : 3u;
                const float prob = is_rock ? std::min(0.92f, slope_n * 1.4f + (on_talus ? 0.45f : 0.0f)) : 0.45f;
                if (hash_unit_f32(seed, id, 41u) > prob) continue;
                const float scale = instance_scale(proto_id, id);
                const float r = inst->prototypes[proto_id].footprint_radius * scale;
                if (grid.has_conflict(wx, wz, r, 2u)) continue;

                emit_instance(wx, h, wz, n, proto_id, 0.7f, scale, r, id);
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
