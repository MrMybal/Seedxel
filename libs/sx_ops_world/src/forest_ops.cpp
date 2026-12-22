#include "foliage_sites.hpp"
#include "sx/core/parallel.hpp"
#include "sx/ops/world_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace sx::ops::foliage {

namespace {

using world_detail::param_f32;
using world_detail::param_seed;

constexpr float kPi = 3.14159265f;
constexpr float kNever = -1.0f;

struct Species {
    const char* name;
    const char* mesh;       // Species name of build_tree_mesh()
    float temp_c, temp_w;   // Optimum and tolerance of the mean annual temperature
    float moist, moist_w;   // Optimum and tolerance of the soil moisture (0..1)
    float light_need;       // Share of full light under which the species declines
    float growth;           // Per year, towards max_height
    float max_height;
    float crown_ratio;      // Crown radius / height
    float lifespan;         // Years
    float seeding;          // Relative number of seedlings
};

// Prototype ids 0 (pine) and 1 (oak) match foliage.ecosystem.
constexpr std::array<Species, 5> kSpecies{{
    {"Pine", "pine", 4.0f, 7.0f, 0.35f, 0.35f, 0.65f, 0.030f, 27.0f, 0.15f, 220.0f, 0.70f},
    {"Oak", "oak", 12.0f, 5.5f, 0.45f, 0.30f, 0.35f, 0.020f, 25.0f, 0.27f, 350.0f, 0.45f},
    {"Birch", "birch", 6.0f, 7.0f, 0.55f, 0.35f, 0.85f, 0.048f, 20.0f, 0.17f, 90.0f, 1.00f},
    {"Maple", "autumn_maple", 9.0f, 5.0f, 0.65f, 0.25f, 0.25f, 0.026f, 23.0f, 0.24f, 200.0f, 0.45f},
    {"Cypress", "cypress", 17.0f, 5.0f, 0.30f, 0.25f, 0.55f, 0.025f, 19.0f, 0.09f, 300.0f, 0.60f},
}};
constexpr std::size_t kSpeciesCount = kSpecies.size();

float bell(float v, float optimum, float width) {
    const float t = (v - optimum) / width;
    return std::exp(-t * t);
}

struct SiteClimate {
    float temp_c = 10.0f;
    float moisture = 0.45f;
    float slope = 0.0f;
};

struct ClimateSettings {
    float base_temp_c = 11.0f;
    float lapse_c_per_m = 0.085f;
    float season_offset_c = 0.0f; // Of the 'temperature' layer relative to the annual mean
};

SiteClimate climate_at(const SiteMap& site, const ClimateSettings& cs, float x, float z) {
    SiteClimate c;
    const Vec3f n = site.normal(x, z, c.slope);
    // Same sun as biome.climate_seasons; flat ground is the reference.
    const Vec3f sun = normalize({0.45f, 0.72f, 0.52f});
    const float exposure = std::clamp(n.x * sun.x + n.y * sun.y + n.z * sun.z, 0.0f, 1.0f) - sun.y;
    const float layer_temp = site.mask(site.temperature, x, z, std::numeric_limits<float>::quiet_NaN());
    c.temp_c = std::isfinite(layer_temp) ? layer_temp - cs.season_offset_c
                                         : cs.base_temp_c - site.height(x, z) * cs.lapse_c_per_m + exposure * 4.5f;
    float moist = 0.45f;
    if (site.moisture) moist = site.mask(site.moisture, x, z, moist);
    else if (site.flow) moist = 0.35f + std::clamp(site.mask(site.flow, x, z, 0.0f) * 0.3f, 0.0f, 0.6f);
    // Sun-facing slopes dry out, and steep ground does not hold water.
    c.moisture = std::clamp((std::isfinite(moist) ? moist : 0.45f) + 0.15f - 0.35f * exposure - 0.3f * c.slope, 0.0f, 1.0f);
    return c;
}

float fitness(const Species& s, const SiteClimate& c, float max_slope) {
    if (!(c.slope <= max_slope)) return 0.0f;
    const float slope = std::clamp((max_slope - c.slope) / std::max(1.0e-3f, 0.4f * max_slope), 0.0f, 1.0f);
    return bell(c.temp_c, s.temp_c, s.temp_w) * bell(c.moisture, s.moist, s.moist_w) * slope;
}

enum class TreeState : uint8_t { Alive, Snag, Log, Gone };

struct Tree {
    float x = 0.0f, z = 0.0f;
    uint32_t id = 0;
    uint8_t species = 0;
    TreeState state = TreeState::Alive;
    bool snapped = false;     // Broke above ground when it fell: leaves a stump
    float fit = 0.0f;
    float born = 0.0f;        // Simulation year
    float died = kNever;
    float fell = kNever;
    float height = 0.3f;
    float light = 1.0f;
};

float crown_radius(const Tree& t) {
    // Trees in the open spread out, crowded trees stay narrow.
    return std::max(0.3f, t.height * kSpecies[t.species].crown_ratio * (0.65f + 0.45f * t.light));
}

struct ForestSettings {
    uint32_t seed = 0;
    float years = 120.0f;
    float density = 1.0f;
    float storms = 0.3f;
    float max_slope = 0.42f;
    ClimateSettings climate;
    Clearance clearance;
};

bool plantable(const SiteMap& site, float x, float z) {
    const bool in_park = site.mask(site.park_mask, x, z, 0.0f) > 0.35f;
    if (!in_park && site.mask(site.urban_mask, x, z, 0.0f) > 0.30f) return false;
    if (site.mask(site.talus_mask, x, z, 0.0f) > 0.55f) return false;
    return !(site.mask(site.crop_mask, x, z, 0.0f) > 0.0f);
}

StratumGrid living_grid(const SiteMap& site, const std::vector<Tree>& trees, std::vector<uint32_t>& members) {
    StratumGrid grid(site.world_x(), site.world_z(), 4.0f);
    members.clear();
    for (std::size_t i = 0; i < trees.size(); ++i) {
        if (trees[i].state != TreeState::Alive) continue;
        grid.insert(trees[i].x, trees[i].z, crown_radius(trees[i]));
        members.push_back(static_cast<uint32_t>(i));
    }
    return grid;
}

// Light reaching a crown of the given height and radius: neighbours shade by overlap and by how much they tower above.
float light_at(const std::vector<Tree>& trees, const StratumGrid& grid, const std::vector<uint32_t>& members, float x, float z,
               float height, float radius, uint32_t self) {
    float shade = 0.0f;
    grid.for_each_within(x, z, radius + grid.max_radius(), [&](uint32_t k, float d) {
        const uint32_t j = members[k];
        if (j == self) return;
        const Tree& o = trees[j];
        const float reach = radius + crown_radius(o);
        if (d >= reach) return;
        shade += (1.0f - d / reach) * std::min(2.0f, (o.height / std::max(0.3f, height)) * (o.height / std::max(0.3f, height)));
    });
    return std::exp(-0.9f * shade);
}

// Individual-based succession from bare ground, in steps of at most ten years. Within a step every tree reads the
// state left by the previous one, so the loops run in parallel with the same result for any thread count.
std::vector<Tree> grow_forest(const SiteMap& site, const ForestSettings& s) {
    std::vector<Tree> trees;
    const int steps = static_cast<int>(std::ceil(s.years / 10.0f));
    if (steps <= 0) return trees;
    const float dt = s.years / static_cast<float>(steps);
    const double hectares = static_cast<double>(site.world_x()) * static_cast<double>(site.world_z()) / 10000.0;
    const std::size_t seedlings = static_cast<std::size_t>(
        std::min(4.0e6 / static_cast<double>(steps), hectares * 4.5 * static_cast<double>(dt * s.density)));

    std::vector<uint32_t> members;
    for (int step = 0; step < steps; ++step) {
        const float now = dt * static_cast<float>(step + 1);
        const uint32_t step_seed = hash_u32(s.seed ^ hash_u32(static_cast<uint32_t>(step) + 0x51F15EEDu));

        // 1. Growth, suppression, senescence, storms, decay
        if (!trees.empty()) {
            const StratumGrid grid = living_grid(site, trees, members);
            std::vector<Tree> next(trees.size());
            parallel_for(0, trees.size(), 512, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) {
                    Tree t = trees[i];
                    const float roll = hash_unit_f32(step_seed, t.id, 1u), roll2 = hash_unit_f32(step_seed, t.id, 2u);
                    if (t.state == TreeState::Alive) {
                        const Species& sp = kSpecies[t.species];
                        t.light = light_at(trees, grid, members, t.x, t.z, t.height, crown_radius(trees[i]), static_cast<uint32_t>(i));
                        const float vigour = std::min(1.0f, t.light / sp.light_need);
                        const float ceiling = sp.max_height * (0.45f + 0.55f * t.fit);
                        t.height += std::max(0.0f, ceiling - t.height) * (1.0f - std::exp(-sp.growth * dt * vigour));
                        const float age = now - t.born;
                        const float senescence = 1.0f / (1.0f + std::exp((sp.lifespan - age) / (0.10f * sp.lifespan)));
                        const float suppression = vigour < 0.7f ? 0.9f * (1.0f - vigour / 0.7f) : 0.0f;
                        const float per_decade = dt / 10.0f;
                        const float storm = s.storms * 0.05f * std::min(1.0f, t.height / 25.0f) * per_decade;
                        if (roll < storm) {
                            t.state = TreeState::Log;
                            t.snapped = roll2 < 0.5f;
                            t.died = t.fell = now;
                        } else if (roll < storm + (senescence * 0.35f + suppression + 0.01f) * per_decade) {
                            // Saplings rot away unnoticed
                            t.state = t.height < 4.0f ? TreeState::Gone : TreeState::Snag;
                            t.died = now;
                        }
                    } else if (t.state == TreeState::Snag && now - t.died > 8.0f + 25.0f * hash_unit_f32(s.seed, t.id, 5u)) {
                        t.state = TreeState::Log;
                        t.snapped = roll2 < 0.6f;
                        t.fell = now;
                    } else if (t.state == TreeState::Log && now - t.fell > 20.0f + 35.0f * hash_unit_f32(s.seed, t.id, 6u)) {
                        t.state = TreeState::Gone;
                    }
                    next[i] = t;
                }
            });
            next.erase(std::remove_if(next.begin(), next.end(), [](const Tree& t) { return t.state == TreeState::Gone; }), next.end());
            trees.swap(next);
        }

        // 2. Seedlings settle where the climate suits them and enough light reaches the ground
        StratumGrid grid = living_grid(site, trees, members);
        std::vector<Tree> sown(seedlings);
        parallel_for(0, seedlings, 512, [&](std::size_t b, std::size_t e) {
            for (std::size_t k = b; k < e; ++k) {
                const uint32_t id = static_cast<uint32_t>(static_cast<std::size_t>(step) * seedlings + k);
                const float x = hash_unit_f32(s.seed, id, 11u) * site.world_x(), z = hash_unit_f32(s.seed, id, 13u) * site.world_z();
                if (!plantable(site, x, z) || !std::isfinite(site.height(x, z))) continue;
                const SiteClimate climate = climate_at(site, s.climate, x, z);
                std::array<float, kSpeciesCount> fit{};
                float best = 0.0f;
                for (std::size_t sp = 0; sp < kSpeciesCount; ++sp) best = std::max(best, fit[sp] = fitness(kSpecies[sp], climate, s.max_slope));
                if (best < 0.08f || hash_unit_f32(s.seed, id, 17u) > 0.35f + 0.65f * best) continue;
                if (!site.is_free(x, z, s.clearance)) continue;
                const float light = light_at(trees, grid, members, x, z, 4.0f, 0.6f, 0xFFFFFFFFu);
                std::array<float, kSpeciesCount> weight{};
                float total = 0.0f;
                for (std::size_t sp = 0; sp < kSpeciesCount; ++sp) {
                    if (fit[sp] < 0.05f || light < 0.7f * kSpecies[sp].light_need) continue;
                    total += weight[sp] = fit[sp] * fit[sp] * kSpecies[sp].seeding;
                }
                if (total <= 0.0f) continue;
                float pick = hash_unit_f32(s.seed, id, 19u) * total;
                std::size_t chosen = kSpeciesCount;
                for (std::size_t sp = 0; sp < kSpeciesCount; ++sp) {
                    if (weight[sp] <= 0.0f) continue;
                    chosen = sp;
                    if ((pick -= weight[sp]) < 0.0f) break;
                }
                Tree& t = sown[k];
                t.x = x;
                t.z = z;
                t.id = id;
                t.species = static_cast<uint8_t>(chosen);
                t.fit = fit[chosen];
                t.born = now - dt * hash_unit_f32(s.seed, id, 23u);
                t.light = light;
                t.height = 0.3f + kSpecies[chosen].max_height * (1.0f - std::exp(-kSpecies[chosen].growth * (now - t.born)));
            }
        });
        constexpr float kStemSpacing = 0.75f;
        StratumGrid stems(site.world_x(), site.world_z(), kStemSpacing);
        for (const Tree& t : trees) stems.insert(t.x, t.z, kStemSpacing);
        for (const Tree& t : sown) {
            if (t.fit <= 0.0f || stems.has_conflict(t.x, t.z, kStemSpacing, 1.0f)) continue;
            stems.insert(t.x, t.z, kStemSpacing);
            trees.push_back(t);
        }
    }
    return trees;
}

// Walking trails: least-effort routes from a road to viewpoints, each one starting from the network already laid out.
std::size_t lay_paths(const SiteMap& site, CurveNetwork& net, const ForestSettings& s, std::size_t count, float width_m) {
    if (count == 0) return 0;
    const float pitch = std::max({6.0f, site.world_x() / 192.0f, site.world_z() / 192.0f});
    const int32_t nx = std::max(2, static_cast<int32_t>(site.world_x() / pitch)), nz = std::max(2, static_cast<int32_t>(site.world_z() / pitch));
    const float px = site.world_x() / static_cast<float>(nx), pz = site.world_z() / static_cast<float>(nz);
    const std::size_t cells = static_cast<std::size_t>(nx) * static_cast<std::size_t>(nz);
    const auto center = [&](std::size_t c) {
        return Vec3f{(static_cast<float>(c % static_cast<std::size_t>(nx)) + 0.5f) * px, 0.0f, (static_cast<float>(c / static_cast<std::size_t>(nx)) + 0.5f) * pz};
    };
    const auto cell_of = [&](float x, float z) {
        const int32_t cx = std::clamp(static_cast<int32_t>(x / px), 0, nx - 1), cz = std::clamp(static_cast<int32_t>(z / pz), 0, nz - 1);
        return static_cast<std::size_t>(cz) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(cx);
    };
    std::vector<float> level(cells);
    std::vector<uint8_t> open(cells, 0u);
    parallel_for(0, cells, 1024, [&](std::size_t b, std::size_t e) {
        const float half = 0.5f * width_m;
        const Clearance keep{half + 1.0f, 0.0f, half + 2.0f, half + 2.0f + 0.5f * pitch};
        for (std::size_t c = b; c < e; ++c) {
            const Vec3f p = center(c);
            level[c] = site.height(p.x, p.z);
            open[c] = std::isfinite(level[c]) && plantable(site, p.x, p.z) && site.is_free(p.x, p.z, keep) ? 1u : 0u;
        }
    });

    std::vector<uint32_t> trailheads; // Road nodes, then the ends of the paths already laid out
    std::vector<uint8_t> has_road(net.nodes.size(), 0u);
    for (const CurveEdge& e : net.edges) {
        if (e.road_class == RoadClass::River || e.road_class == RoadClass::Rail || e.is_tunnel || e.is_elevated || e.is_bridge) continue;
        if (e.start_node < has_road.size()) has_road[e.start_node] = 1u;
        if (e.end_node < has_road.size()) has_road[e.end_node] = 1u;
    }
    for (std::size_t i = 0; i < has_road.size(); ++i) {
        if (has_road[i] != 0u) trailheads.push_back(static_cast<uint32_t>(i));
    }
    const auto add_node = [&](const Vec3f& p) {
        const uint32_t id = static_cast<uint32_t>(net.nodes.size());
        net.nodes.push_back({id, {p.x, site.height(p.x, p.z), p.z}, {}});
        return id;
    };

    std::size_t laid = 0;
    for (std::size_t k = 0; k < 4u * count && laid < count; ++k) {
        const uint32_t rs = hash_u32(s.seed ^ hash_u32(static_cast<uint32_t>(k) + 0x7A11u));
        // Viewpoint: the highest of a few open places
        std::size_t goal = cells;
        for (uint32_t c = 0; c < 64u; ++c) {
            const std::size_t cand = cell_of(hash_unit_f32(rs, c, 1u) * site.world_x(), hash_unit_f32(rs, c, 2u) * site.world_z());
            if (open[cand] != 0u && (goal == cells || (c < 24u && level[cand] > level[goal]))) goal = cand;
        }
        if (goal == cells) break;
        const Vec3f g = center(goal);

        uint32_t start = UINT32_MAX;
        float best = std::numeric_limits<float>::infinity();
        for (const uint32_t nid : trailheads) {
            const Vec3f& p = net.nodes[nid].position;
            const float d = std::hypot(p.x - g.x, p.z - g.z);
            if (d > 4.0f * pitch && d < best) {
                best = d;
                start = nid;
            }
        }
        if (start == UINT32_MAX) {
            if (!trailheads.empty()) continue;
            std::size_t from = cells;
            for (uint32_t c = 0; c < 64u && from == cells; ++c) {
                const std::size_t cand = cell_of(hash_unit_f32(rs, c, 3u) * site.world_x(), hash_unit_f32(rs, c, 4u) * site.world_z());
                const Vec3f p = center(cand);
                if (open[cand] != 0u && std::hypot(p.x - g.x, p.z - g.z) > 0.25f * std::min(site.world_x(), site.world_z())) from = cand;
            }
            if (from == cells) continue;
            start = add_node(center(from));
            trailheads.push_back(start);
        }

        // Dijkstra from the trailhead. The first metres may cross the verge of the road it leaves.
        const Vec3f origin = net.nodes[start].position;
        const std::size_t source = cell_of(origin.x, origin.z);
        std::vector<float> cost(cells, std::numeric_limits<float>::infinity());
        std::vector<uint32_t> from(cells, UINT32_MAX);
        using Entry = std::pair<float, uint32_t>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
        cost[source] = 0.0f;
        queue.push({0.0f, static_cast<uint32_t>(source)});
        while (!queue.empty()) {
            const auto [d, c] = queue.top();
            queue.pop();
            if (d > cost[c]) continue;
            if (c == goal) break;
            const int32_t cx = static_cast<int32_t>(c % static_cast<uint32_t>(nx)), cz = static_cast<int32_t>(c / static_cast<uint32_t>(nx));
            for (int32_t dz = -1; dz <= 1; ++dz) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    if ((dx == 0 && dz == 0) || cx + dx < 0 || cz + dz < 0 || cx + dx >= nx || cz + dz >= nz) continue;
                    const std::size_t q = static_cast<std::size_t>(cz + dz) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(cx + dx);
                    const Vec3f p = center(q);
                    if (open[q] == 0u && std::hypot(p.x - origin.x, p.z - origin.z) > 25.0f) continue;
                    if (!std::isfinite(level[q]) || !site.is_free(p.x, p.z, Clearance{-1.0e6f, -1.0e6f, 1.0f, 1.0f})) continue;
                    const float run = std::hypot(static_cast<float>(dx) * px, static_cast<float>(dz) * pz);
                    const float grade = std::abs(level[q] - level[c]) / run;
                    const float total = d + run * (1.0f + 40.0f * grade * grade + 0.35f * hash_unit_f32(s.seed, static_cast<uint32_t>(q), 97u));
                    if (total < cost[q]) {
                        cost[q] = total;
                        from[q] = c;
                        queue.push({total, static_cast<uint32_t>(q)});
                    }
                }
            }
        }
        if (!(cost[goal] < std::numeric_limits<float>::infinity()) || goal == source) continue;

        std::vector<Vec3f> line;
        for (uint32_t c = static_cast<uint32_t>(goal); c != source; c = from[c]) line.push_back(center(c));
        line.push_back(origin);
        std::reverse(line.begin(), line.end());
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t i = 1; i + 1 < line.size(); ++i) line[i] = line[i - 1] * 0.25f + line[i] * 0.5f + line[i + 1] * 0.25f;
        }
        for (Vec3f& p : line) p.y = site.height(p.x, p.z);
        line.front() = origin;

        CurveEdge e;
        e.id = static_cast<uint32_t>(net.edges.size());
        e.start_node = start;
        e.end_node = add_node(line.back());
        e.road_class = RoadClass::Path;
        e.width = width_m;
        e.sidewalk_width = 0.0f;
        e.lanes = 1;
        e.speed_limit_kmh = 6.0f;
        e.samples = std::move(line);
        net.nodes[e.start_node].incident_edges.push_back(e.id);
        net.nodes[e.end_node].incident_edges.push_back(e.id);
        trailheads.push_back(e.end_node);
        net.edges.push_back(std::move(e));
        ++laid;
    }
    return laid;
}

// Prototype layout of foliage.forest
constexpr uint32_t kShrub = 2, kGrass = 3, kRock = 4;
constexpr std::size_t kMatureVariants = 2;

} // namespace

void register_forest_operator(graph::OperatorRegistry& registry) {
    using namespace graph;
    registry.register_op({
        "foliage.forest",
        "Foliage",
        "Grows a forest from bare ground over a number of years: seedlings, competition for light, succession from pioneers to shade-tolerant "
        "species, ageing, storms and dead wood. Species follow temperature, moisture, altitude, slope and aspect. Outputs instances with "
        "tree meshes and ages (living trees, saplings, snags, fallen logs, stumps, shrubs, grass, rocks) and walking trails as Path curves. "
        "Replaces upstream plants and keeps the other instances.",
        1,
        1,
        {
            {"seed", "Seed", "Deterministic RNG seed", int64_t{1234}},
            {"years", "Years", "Simulated years since bare ground (0..500)", 120.0},
            {"density", "Density", "Multiplier on the number of seedlings", 1.0},
            {"base_temp_c", "Base Temperature (C)", "Mean annual temperature at altitude 0, used without a 'temperature' layer", 11.0},
            {"lapse_c_per_100m", "Lapse Rate (C / 100 m)", "Cooling with altitude; the default matches biome.climate_seasons (nature: 0.65)", 8.5},
            {"max_tree_slope_deg", "Max Tree Slope (deg)", "Maximum terrain slope for trees", 38.0},
            {"storms", "Storms", "Frequency of windthrow (0..1)", 0.3},
            {"dead_wood", "Dead Wood", "Share of the snags, fallen logs and stumps that is kept (0..1)", 1.0},
            {"undergrowth", "Undergrowth", "Multiplier on shrubs, grass and rocks", 1.0},
            {"paths", "Walking Trails", "Number of trails from the roads to viewpoints", int64_t{3}},
            {"path_width_m", "Trail Width (m)", "Width of the trails", 1.8},
            {"road_setback_m", "Road Setback (m)", "Minimum clearance outside road edges", 4.5},
            {"building_clearance_m", "Building Clearance (m)", "Minimum distance between a trunk and a building footprint", 4.0},
            {"water_clearance_m", "Water Clearance (m)", "Minimum distance between a trunk and the shore", 1.5},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty()) {
                res.error = "foliage.forest requires a heightfield on input 0";
                return res;
            }
            ForestSettings s;
            s.seed = param_seed(node, "seed", 1234);
            s.years = param_f32(node, "years", 120.0, 0.0, 500.0);
            s.density = param_f32(node, "density", 1.0, 0.0, 10.0);
            s.storms = param_f32(node, "storms", 0.3, 0.0, 1.0);
            s.max_slope = param_f32(node, "max_tree_slope_deg", 38.0, 0.0, 90.0) / 90.0f;
            s.climate.base_temp_c = param_f32(node, "base_temp_c", 11.0, -60.0, 60.0);
            s.climate.lapse_c_per_m = param_f32(node, "lapse_c_per_100m", 8.5, 0.0, 100.0) * 0.01f;
            s.clearance.road_m = param_f32(node, "road_setback_m", 4.5, 0.0, 500.0);
            s.clearance.trail_m = 0.8f;
            s.clearance.building_m = param_f32(node, "building_clearance_m", 4.0, 0.0, 200.0);
            s.clearance.water_m = param_f32(node, "water_clearance_m", 1.5, 0.0, 200.0);
            const float dead_wood = param_f32(node, "dead_wood", 1.0, 0.0, 1.0);
            const float undergrowth = param_f32(node, "undergrowth", 1.0, 0.0, 10.0);
            const float path_width = param_f32(node, "path_width_m", 1.8, 0.5, 6.0);
            const std::size_t path_count = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "paths", 3), 0, 32));

            // biome.climate_seasons writes the temperature of its season; species follow the annual mean.
            if (const auto it = inputs[0].metadata.find("biome_season"); it != inputs[0].metadata.end()) {
                s.climate.season_offset_c = it->second == "3" ? -14.0f : (it->second == "2" ? -3.0f : (it->second == "1" ? 6.0f : 0.0f));
            }

            Clearance reach = s.clearance;
            const float cell_reach = inputs[0].heightfield
                ? std::max({6.0f, inputs[0].heightfield->world_size_x / 192.0f, inputs[0].heightfield->world_size_z / 192.0f}) : 6.0f;
            reach.water_m = std::max(reach.water_m, path_width + 2.0f + cell_reach);
            reach.building_m = std::max(reach.building_m, path_width + 2.0f);
            reach.road_m = std::max(reach.road_m, path_width + 1.0f);
            SiteMap site;
            if (!site.init(inputs[0], inputs[0].curves.get(), "foliage.forest", ctx, res, reach)) return res;

            std::shared_ptr<const CurveNetwork> curves = inputs[0].curves;
            std::size_t laid_paths = 0;
            if (path_count > 0) {
                auto net = curves ? std::make_shared<CurveNetwork>(*curves) : std::make_shared<CurveNetwork>();
                laid_paths = lay_paths(site, *net, s, path_count, path_width);
                if (laid_paths > 0) {
                    curves = std::move(net);
                    site = SiteMap{};
                    if (!site.init(inputs[0], curves.get(), "foliage.forest", ctx, res, reach)) return res;
                }
            }

            const std::vector<Tree> trees = grow_forest(site, s);

            // Prototypes: the shared five, then per species a second mature shape, a sapling and a snag, then stump and log.
            auto inst = std::make_shared<InstanceSet>();
            const auto nominal = [](const Species& sp) { return 0.75f * sp.max_height; };
            std::vector<TreeMeshKey> keys;
            for (std::size_t i = 0; i < kSpeciesCount; ++i) {
                const Species& sp = kSpecies[i];
                const float h = nominal(sp);
                const uint32_t shape = 100u + 10u * static_cast<uint32_t>(i);
                keys.push_back({sp.mesh, h, h * sp.crown_ratio, shape, false, false});
                keys.push_back({sp.mesh, h, h * sp.crown_ratio, shape + 1u, false, false});
                keys.push_back({sp.mesh, 4.0f, 4.0f * sp.crown_ratio, shape + 2u, false, false});
                keys.push_back({sp.mesh, h, 0.6f * h * sp.crown_ratio, shape + 3u, true, false});
            }
            keys.push_back({"bush", 1.8f, 1.2f, 13u, false, false});
            constexpr float kStumpTree = 18.0f; // Height of the tree the stump prototype comes from
            keys.push_back({"oak", kStumpTree, 1.0f, 200u, false, true});
            const auto meshes = tree_meshes(keys);

            std::array<std::array<uint32_t, kMatureVariants>, kSpeciesCount> mature{};
            std::array<uint32_t, kSpeciesCount> young{}, snag{}, log{};
            const auto add_proto = [&](std::string name, const char* category, float footprint, uint32_t stratum, std::shared_ptr<const PolyMesh> mesh) {
                const uint32_t id = static_cast<uint32_t>(inst->prototypes.size());
                inst->prototypes.push_back({id, std::move(name), category, "", footprint, 0.1f, 1.5f, stratum, std::move(mesh)});
                return id;
            };
            const auto mature_proto = [&](std::size_t i, std::size_t variant) {
                const Species& sp = kSpecies[i];
                mature[i][variant] = add_proto(std::string(sp.name) + (variant == 0 ? "" : "B"), "canopy_tree", nominal(sp) * sp.crown_ratio, 0u, meshes[4u * i + variant]);
            };
            mature_proto(0, 0);
            mature_proto(1, 0);
            const std::size_t shared_mesh = 4u * kSpeciesCount;
            inst->prototypes.push_back({kShrub, "UnderstoryShrub", "understory_shrub", "", 2.1f, 0.70f, 1.30f, 1, meshes[shared_mesh]});
            inst->prototypes.push_back({kGrass, "GrassTuft", "grass_tuft", "", 0.85f, 0.65f, 1.40f, 2, grass_mesh()});
            inst->prototypes.push_back({kRock, "ScreeBoulder", "rock", "", 1.6f, 0.60f, 1.80f, 2, rock_mesh()});
            for (std::size_t i = 0; i < kSpeciesCount; ++i) {
                const Species& sp = kSpecies[i];
                const std::string name = sp.name;
                if (i >= 2) mature_proto(i, 0);
                mature_proto(i, 1);
                young[i] = add_proto(name + "Sapling", "canopy_tree", 4.0f * sp.crown_ratio, 1u, meshes[4u * i + 2u]);
                snag[i] = add_proto(name + "Snag", "dead_tree", 1.0f, 0u, meshes[4u * i + 3u]);
                log[i] = add_proto(name + "Log", "fallen_log", 1.0f, 2u, meshes[4u * i + 3u]);
            }
            const uint32_t stump = add_proto("Stump", "stump", 0.6f, 2u, meshes[shared_mesh + 1u]);

            StratumGrid canopy(site.world_x(), site.world_z(), 3.0f);
            const auto emit = [&](const Tree& t, uint32_t proto, const Vec3f& pos, const Vec3f& n, float yaw, const Vec3f& tilt, float scale, float widen, float health) {
                inst->positions.push_back(pos);
                inst->normals.push_back(n);
                inst->yaw_radians.push_back(yaw);
                inst->scales.push_back(scale);
                inst->prototype_ids.push_back(proto);
                inst->health.push_back(std::clamp(health, 0.0f, 1.0f));
                inst->scales3.push_back({widen, 1.0f, widen});
                inst->tilts_rad.push_back(tilt);
                inst->ages_years.push_back(std::max(0.0f, (t.died >= 0.0f ? t.died : s.years) - t.born));
            };
            std::array<std::size_t, kSpeciesCount> per_species{};
            std::size_t living = 0, snags = 0, logs = 0, stumps = 0;
            double age_sum = 0.0;
            for (const Tree& t : trees) {
                const Species& sp = kSpecies[t.species];
                float slope = 0.0f;
                const Vec3f n = site.normal(t.x, t.z, slope);
                const Vec3f ground{t.x, site.height(t.x, t.z), t.z};
                const float yaw = hash_unit_f32(s.seed, t.id, 73u) * 2.0f * kPi;
                const auto wobble = [&](uint32_t salt, float amount) { return (hash_unit_f32(s.seed, t.id, salt) - 0.5f) * 2.0f * amount; };
                if (t.state == TreeState::Alive) {
                    const bool sapling = t.height < 6.0f;
                    const float base = sapling ? 4.0f : nominal(sp);
                    const float scale = t.height / base;
                    const float widen = std::clamp(crown_radius(t) / (t.height * sp.crown_ratio), 0.6f, 1.3f);
                    const std::size_t variant = hash_unit_f32(s.seed, t.id, 79u) < 0.5f ? 0u : 1u;
                    emit(t, sapling ? young[t.species] : mature[t.species][variant], ground, n, yaw, {wobble(80u, 0.04f), 0.0f, wobble(81u, 0.04f)},
                         scale, widen, 0.35f + 0.4f * t.light + 0.25f * t.fit);
                    canopy.insert(t.x, t.z, std::max(0.5f, crown_radius(t)));
                    ++living;
                    ++per_species[t.species];
                    age_sum += static_cast<double>(s.years - t.born);
                    continue;
                }
                if (hash_unit_f32(s.seed, t.id, 83u) >= dead_wood) continue;
                const float scale = t.height / nominal(sp);
                if (t.state == TreeState::Snag) {
                    emit(t, snag[t.species], ground, n, yaw, {wobble(80u, 0.10f), 0.0f, wobble(81u, 0.10f)}, scale, 1.0f, 0.1f);
                    canopy.insert(t.x, t.z, 0.6f);
                    ++snags;
                    continue;
                }
                const float stump_height = 0.8f;
                if (t.snapped) {
                    emit(t, stump, ground, n, yaw, Vec3f{}, t.height / kStumpTree, 1.0f, 0.1f);
                    ++stumps;
                }
                // Falls in the first direction that leaves roads, trails, buildings and water alone.
                for (uint32_t attempt = 0; attempt < 8u; ++attempt) {
                    const float dir = yaw + static_cast<float>(attempt) * 0.785398f;
                    const Vec3f d{-std::sin(dir), 0.0f, std::cos(dir)}; // World direction of local +Z
                    const float lead = t.snapped ? stump_height : 0.0f;
                    const Vec3f foot{t.x + d.x * lead, 0.0f, t.z + d.z * lead}, tip{t.x + d.x * (lead + t.height), 0.0f, t.z + d.z * (lead + t.height)};
                    if (tip.x < 0.0f || tip.z < 0.0f || tip.x > site.world_x() || tip.z > site.world_z()) continue;
                    bool free = true;
                    for (float f = 0.0f; f <= 1.0f && free; f += std::min(0.5f, 2.0f / std::max(1.0f, t.height))) {
                        free = site.is_free(foot.x + (tip.x - foot.x) * f, foot.z + (tip.z - foot.z) * f, {0.8f, 0.4f, 0.8f, 0.5f});
                    }
                    free = free && site.is_free(tip.x, tip.z, {0.8f, 0.4f, 0.8f, 0.5f});
                    if (!free) continue;
                    const float y0 = site.height(foot.x, foot.z), y1 = site.height(tip.x, tip.z);
                    const float lie = 0.5f * kPi - std::atan2(y1 - y0, t.height);
                    emit(t, log[t.species], {foot.x, y0 + 0.02f * t.height, foot.z}, n, dir, {lie, 0.0f, 0.0f}, scale, 1.0f, 0.1f);
                    ++logs;
                    break;
                }
            }

            ScatterSettings scatter;
            scatter.seed = hash_u32(s.seed ^ 0x5C4B1u);
            scatter.shrub_candidates = scaled_candidates(20000u, site, true, undergrowth, 2000000u);
            scatter.ground_candidates = scaled_candidates(30000u, site, true, undergrowth, 4000000u);
            scatter.clearance = s.clearance;
            scatter.tree_radius = 4.0f;
            scatter.max_tree_slope = s.max_slope;
            scatter.avoid_crops = true;
            scatter_undergrowth(site, canopy, scatter, *inst);
            inst->scales3.resize(inst->count(), {1.0f, 1.0f, 1.0f});
            inst->tilts_rad.resize(inst->count(), Vec3f{});
            inst->ages_years.resize(inst->count(), 0.0f);
            if (inputs[0].instances) append_non_foliage(*inputs[0].instances, *inst);

            res.output = inputs[0];
            res.output.curves = curves;
            res.output.points = mirror_points(*inst);
            res.output.instances = std::move(inst);
            auto& meta = res.output.metadata;
            meta["forest_living_trees"] = std::to_string(living);
            meta["forest_snags"] = std::to_string(snags);
            meta["forest_logs"] = std::to_string(logs);
            meta["forest_stumps"] = std::to_string(stumps);
            meta["forest_mean_age_years"] = std::to_string(living > 0 ? age_sum / static_cast<double>(living) : 0.0);
            meta["forest_paths"] = std::to_string(laid_paths);
            for (std::size_t i = 0; i < kSpeciesCount; ++i) {
                std::string key = std::string("forest_species_") + kSpecies[i].mesh;
                meta[key] = std::to_string(per_species[i]);
            }
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops::foliage
