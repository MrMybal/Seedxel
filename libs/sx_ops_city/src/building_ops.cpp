#include "sx/ops/city_ops.hpp"

#include "building_solver.hpp"
#include "city_layout.hpp"

#include "sx/core/hash.hpp"
#include "sx/core/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sx::ops {

void register_city_mesh_operators(graph::OperatorRegistry& reg);
void register_nav_operators(graph::OperatorRegistry& reg);
void register_micro_detail_operators(graph::OperatorRegistry& reg);

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int64_t kMaxBuildings = 20000;
constexpr float kAlleyWidthM = 5.0f;
constexpr float kFloorAboveGroundM = 0.12f; // The ground floor stands this much above the levelled terrain
// density_paint value that keeps the usual height and lot occupation of a zone
constexpr float kUsualDensity = 0.6f;

struct Site {
    BuildingSpec b;
    CityParcel parcel;
    Vec3f prop{0.0f, 0.0f, 0.0f};
    uint32_t number = 0; // Rank among all the lots tried: seeds everything random about the building
    bool has_prop = false;
};

struct GridSampler {
    const Heightfield& hf;
    float cell_x, cell_z;

    explicit GridSampler(const Heightfield& h) : hf(h), cell_x(h.cell_size_x()), cell_z(h.cell_size_z()) {}

    std::size_t cell(float wx, float wz) const {
        const float gx = std::clamp(wx / cell_x, 0.0f, static_cast<float>(hf.width - 1u));
        const float gz = std::clamp(wz / cell_z, 0.0f, static_cast<float>(hf.height - 1u));
        return static_cast<std::size_t>(gz) * hf.width + static_cast<std::size_t>(gx);
    }
    std::size_t nearest(float wx, float wz) const { return cell(wx + cell_x * 0.5f, wz + cell_z * 0.5f); }
    float bilinear(const std::vector<float>& data, float wx, float wz) const {
        const float u = std::clamp(wx / cell_x, 0.0f, static_cast<float>(hf.width - 1u));
        const float v = std::clamp(wz / cell_z, 0.0f, static_cast<float>(hf.height - 1u));
        const std::size_t x0 = static_cast<std::size_t>(u), z0 = static_cast<std::size_t>(v);
        const std::size_t x1 = std::min<std::size_t>(x0 + 1u, hf.width - 1u), z1 = std::min<std::size_t>(z0 + 1u, hf.height - 1u);
        const float fx = u - static_cast<float>(x0), fz = v - static_cast<float>(z0);
        const std::size_t w = hf.width;
        return (data[z0 * w + x0] * (1.0f - fx) + data[z0 * w + x1] * fx) * (1.0f - fz) +
               (data[z1 * w + x0] * (1.0f - fx) + data[z1 * w + x1] * fx) * fz;
    }
    // Calls fn(index, world x, world z) for the grid nodes of a world rectangle.
    template <typename Fn> void for_nodes(float min_x, float max_x, float min_z, float max_z, Fn&& fn) const {
        const int32_t x0 = std::max(0, static_cast<int32_t>(std::floor(min_x / cell_x)));
        const int32_t x1 = std::min(static_cast<int32_t>(hf.width) - 1, static_cast<int32_t>(std::ceil(max_x / cell_x)));
        const int32_t z0 = std::max(0, static_cast<int32_t>(std::floor(min_z / cell_z)));
        const int32_t z1 = std::min(static_cast<int32_t>(hf.height) - 1, static_cast<int32_t>(std::ceil(max_z / cell_z)));
        for (int32_t gz = z0; gz <= z1; ++gz) {
            for (int32_t gx = x0; gx <= x1; ++gx) {
                fn(static_cast<std::size_t>(gz) * hf.width + static_cast<std::size_t>(gx), static_cast<float>(gx) * cell_x, static_cast<float>(gz) * cell_z);
            }
        }
    }
};

struct Bounds2 {
    float min_x = 1e9f, max_x = -1e9f, min_z = 1e9f, max_z = -1e9f;
    explicit Bounds2(const std::vector<Vec3f>& poly) {
        for (const auto& p : poly) {
            min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
            min_z = std::min(min_z, p.z); max_z = std::max(max_z, p.z);
        }
    }
};

float smooth01(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

std::vector<Vec3f> oriented_rect(const Vec3f& center, float yaw, float width, float depth) {
    const float c = std::cos(yaw), s = std::sin(yaw), hw = width * 0.5f, hd = depth * 0.5f;
    auto at = [&](float x, float z) { return Vec3f{center.x + x * c - z * s, center.y, center.z + x * s + z * c}; };
    return {at(-hw, -hd), at(hw, -hd), at(hw, hd), at(-hw, hd)};
}

// Convex outline used for overlap tests: the exact lot of a wall-to-wall building, the full rectangle otherwise.
std::vector<Vec3f> lot_ring(const BuildingSpec& b) {
    if (b.shape == BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 3) return b.footprint_polygon;
    return oriented_rect(b.center, b.yaw_rad, b.width_m, b.depth_m);
}

std::vector<Vec3f> world_outline(const BuildingSpec& b) {
    std::vector<Vec3f> ring;
    for (const auto& p : b.tiers.front().outline) ring.push_back(b.local_to_world(p));
    return ring;
}

// Slope, in degrees, of the plane that fits the ground under a footprint best.
float ground_slope_deg(const GridSampler& grid, const std::vector<float>& heights, const std::vector<Vec3f>& ring) {
    const Bounds2 r(ring);
    double n = 0, sx = 0, sz = 0, sy = 0, sxx = 0, szz = 0, sxz = 0, sxy = 0, szy = 0;
    const float cx = (r.min_x + r.max_x) * 0.5f, cz = (r.min_z + r.max_z) * 0.5f;
    for (int i = 0; i <= 6; ++i) {
        for (int j = 0; j <= 6; ++j) {
            const float x = r.min_x + (r.max_x - r.min_x) * static_cast<float>(i) / 6.0f;
            const float z = r.min_z + (r.max_z - r.min_z) * static_cast<float>(j) / 6.0f;
            if (!point_in_poly_xz(cx + (x - cx) * 0.98f, cz + (z - cz) * 0.98f, ring)) continue;
            const double y = grid.bilinear(heights, x, z), u = x - cx, v = z - cz;
            n += 1; sx += u; sz += v; sy += y;
            sxx += u * u; szz += v * v; sxz += u * v; sxy += u * y; szy += v * y;
        }
    }
    if (n < 4) return 0.0f;
    sxx -= sx * sx / n; szz -= sz * sz / n; sxz -= sx * sz / n; sxy -= sx * sy / n; szy -= sz * sy / n;
    const double det = sxx * szz - sxz * sxz;
    if (det < 1e-6) return 0.0f;
    const double gx = (sxy * szz - szy * sxz) / det, gz = (szy * sxx - sxy * sxz) / det;
    return static_cast<float>(std::atan(std::sqrt(gx * gx + gz * gz)) * 180.0 / 3.14159265358979);
}

// Last year in which buildings of a zone went up.
uint32_t last_building_year(BuildingZone zone) {
    switch (zone) {
        case BuildingZone::Historic: return 1914;
        case BuildingZone::Commercial: return 2005;
        case BuildingZone::Industrial: return 2012;
        default: return 2024;
    }
}

struct StyleInput {
    const UrbanDistrict* district = nullptr;
    float hub_t = 0.0f;   // 1 at the centre of the city .. 0
    float density = 1.0f; // 1 = usual
    uint32_t seed = 0;
    uint32_t number = 0;
    float grid = 4.0f;
    float floor_height = 3.2f;
    bool basements = true;
    bool attics = true;
};

float usual_height_scale(float density) {
    return density <= 1.0f ? 0.45f + 0.55f * density : 1.0f + 0.5f * (density - 1.0f);
}

// Era, wealth, dimensions, height, shape and look of a building. The zone, the lot (for a wall-to-wall building) and
// the position are already set.
void choose_style(BuildingSpec& b, const StyleInput& in) {
    auto r = [&](uint32_t salt) { return hash_unit_f32(in.seed, in.number, salt); };
    const float r1 = r(1u), r2 = r(2u), r3 = r(3u), r4 = r(4u);
    const float grid = in.grid;
    // The counts below are bays of 4 m; other grids keep about the same dimensions.
    auto units = [&](float n) { return grid * std::max(2.0f, std::round(static_cast<float>(static_cast<int>(n)) * 4.0f / grid)); };

    b.floor_height_m = in.floor_height;
    b.wealth = std::clamp(in.district->wealth + (r(5u) - 0.5f) * 0.3f, 0.0f, 1.0f);
    {
        // A district grows outwards from its centre.
        const float dx = b.center.x - in.district->center.x, dz = b.center.z - in.district->center.z;
        const float ring = std::clamp(std::sqrt(dx * dx + dz * dz) / std::max(10.0f, in.district->radius_m), 0.0f, 1.3f) / 1.3f;
        const uint32_t from = in.district->zone == b.zone ? in.district->founded_year : 1890u, to = std::max(from + 5u, last_building_year(b.zone));
        const float t = std::clamp(ring * 0.65f + r(6u) * 0.35f, 0.0f, 1.0f);
        b.construction_year = from + static_cast<uint32_t>(t * static_cast<float>(to - from));
    }
    const uint32_t year = b.construction_year;
    const bool lot = b.shape == BuildingFootprintShape::Polygonal;
    float floors = 1.0f, floor_cap = 60.0f;

    switch (b.zone) {
        case BuildingZone::Downtown:
            b.width_m = units(3.0f + r1 * 3.0f);
            b.depth_m = units(3.0f + r2 * 2.5f);
            floors = std::clamp(5.0f + in.hub_t * 6.5f + r3 * (4.5f + in.hub_t * 4.0f), 5.0f, 16.0f);
            if (year < 1920) floor_cap = 7.0f;
            else if (year < 1945) floor_cap = 12.0f;
            b.facade_material = year < 1945 ? (r(7u) < 0.6f ? "brick" : "concrete") : (r(7u) < 0.35f + 0.4f * b.wealth ? "glass" : "concrete");
            b.basement_floors = b.wealth > 0.7f && floors > 9.0f ? 2u : 1u;
            break;
        case BuildingZone::Historic:
            b.width_m = units(3.0f + r1 * 2.5f);
            b.depth_m = units(3.0f + r2 * 2.0f);
            floors = lot ? 4.0f + r3 * 2.2f : 4.0f + r3 * 2.4f;
            floor_cap = 7.0f;
            b.roof_style = RoofStyle::Mansard;
            b.has_balconies = lot || r4 > 0.35f;
            b.facade_material = r(7u) < 0.25f ? "brick" : "concrete";
            b.basement_floors = 1u;
            b.has_attic = r(8u) < 0.6f;
            break;
        case BuildingZone::Commercial:
            b.width_m = units(3.0f + r1 * 2.2f);
            b.depth_m = units(3.0f + r2 * 1.6f);
            floors = 3.0f + r3 * (lot ? 2.8f : 3.5f);
            if (year < 1900) floor_cap = 6.0f;
            b.roof_style = lot ? RoofStyle::Hip : r4 > 0.5f ? RoofStyle::Mansard : RoofStyle::FlatParapet;
            b.has_balconies = b.roof_style == RoofStyle::FlatParapet;
            b.facade_material = year < 1950 ? (r(7u) < 0.6f ? "brick" : "concrete") : year > 1980 && b.wealth > 0.55f && !lot ? "glass" : "concrete";
            b.basement_floors = r(9u) < 0.6f ? 1u : 0u;
            break;
        case BuildingZone::Industrial:
            b.width_m = units(4.0f + r1 * 3.0f);
            b.depth_m = units(3.0f + r2 * 2.5f);
            floors = 1.0f + r3 * 1.6f;
            floor_cap = 4.0f;
            b.floor_height_m = std::max(in.floor_height, 4.4f);
            b.shape = BuildingFootprintShape::IndustrialHall;
            b.roof_style = year > 1985 && r4 > 0.6f ? RoofStyle::FlatParapet : RoofStyle::Sawtooth;
            b.facade_material = year < 1960 ? "brick" : "concrete";
            break;
        default:
            b.width_m = units(2.0f + r1 * (1.6f + 0.8f * b.wealth));
            b.depth_m = units(2.0f + r2 * 1.5f);
            floors = 1.0f + r3 * 2.4f;
            floor_cap = 5.0f;
            b.shape = r4 > 0.72f ? BuildingFootprintShape::LShape : BuildingFootprintShape::Rectangular;
            b.roof_style = year > 1965 && r(10u) < 0.2f ? RoofStyle::FlatParapet : r4 > 0.5f ? RoofStyle::Gable : RoofStyle::Hip;
            b.facade_material = r(7u) < 0.3f ? "wood" : year < 1945 || r(7u) < 0.6f ? "brick" : "concrete";
            b.basement_floors = r(9u) < 0.45f ? 1u : 0u;
            b.has_attic = r(8u) < 0.5f;
            break;
    }
    b.floors = static_cast<uint32_t>(std::clamp(floors * usual_height_scale(in.density), 1.0f, floor_cap));
    if (b.zone == BuildingZone::Downtown) {
        if (r4 > 0.72f && b.floors >= 7) {
            b.shape = BuildingFootprintShape::Cylindrical;
            b.roof_style = RoofStyle::DomeCrown;
        } else if (b.is_corner || r4 < 0.35f) {
            b.shape = BuildingFootprintShape::LShape;
        } else {
            b.shape = BuildingFootprintShape::SteppedTower;
            b.setback_floors = b.floors >= 7 ? 2u + in.number % 3u : 0u;
        }
    } else if (b.zone == BuildingZone::Historic && !lot) {
        b.shape = b.is_corner ? BuildingFootprintShape::LShape : r4 > 0.45f ? BuildingFootprintShape::UShapeCourtyard : BuildingFootprintShape::Rectangular;
    } else if (b.zone == BuildingZone::Commercial && !lot) {
        b.shape = b.is_corner ? BuildingFootprintShape::LShape : BuildingFootprintShape::Rectangular;
    }
    if (lot) {
        const bool historic = b.zone == BuildingZone::Historic;
        b.has_ground_arcades = true;
        b.has_dormers = historic;
        b.has_corner_turret = historic && b.is_corner && in.number % 2u == 0u;
    } else {
        b.has_dormers = b.roof_style == RoofStyle::Mansard && b.wealth > 0.6f;
    }
    if (!in.basements) b.basement_floors = 0u;
    if (!in.attics) b.has_attic = false;
}

// Front corner of the building at the junction of two streets.
int32_t street_corner_vertex(const BuildingSpec& b, bool at_plus_x) {
    const auto& o = b.tiers.front().outline;
    float front = -1e9f;
    for (const auto& p : o) front = std::max(front, p.z);
    int32_t best = -1;
    for (std::size_t i = 0; i < o.size(); ++i) {
        if (o[i].z < front - 0.5f) continue;
        if (best < 0 || (o[i].x > o[static_cast<std::size_t>(best)].x) == at_plus_x) best = static_cast<int32_t>(i);
    }
    return best;
}

// Order in which the lots are filled when max_buildings is lower than their number: every block gets the same share,
// spread around its perimeter, and a lower limit always keeps a subset of a higher one.
std::vector<std::size_t> spread_order(const std::vector<Site>& sites, uint32_t seed) {
    std::unordered_map<uint32_t, uint32_t> count, next;
    for (const auto& s : sites) ++count[s.b.block_id];
    struct Key { float share; std::size_t index; };
    std::vector<Key> keys(sites.size());
    for (std::size_t i = 0; i < sites.size(); ++i) {
        const uint32_t block = sites[i].b.block_id, n = count[block], k = next[block]++;
        // Van der Corput sequence: the first k lots of a block have shares spread over [0, 1)
        uint32_t rev = k;
        rev = (rev >> 16) | (rev << 16);
        rev = ((rev & 0x00ff00ffu) << 8) | ((rev >> 8) & 0x00ff00ffu);
        rev = ((rev & 0x0f0f0f0fu) << 4) | ((rev >> 4) & 0x0f0f0f0fu);
        rev = ((rev & 0x33333333u) << 2) | ((rev >> 2) & 0x33333333u);
        rev = ((rev & 0x55555555u) << 1) | ((rev >> 1) & 0x55555555u);
        // Loose lots along the roads form one long list: their own random share spreads them as well.
        const float phase = hash_unit_f32(seed, block, 71u) / static_cast<float>(n);
        keys[i] = {block == 0u ? hash_unit_f32(seed, sites[i].number, 72u) : static_cast<float>(rev) / 4294967296.0f + phase, i};
    }
    std::stable_sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) { return a.share < b.share; });
    std::vector<std::size_t> order;
    for (const auto& k : keys) order.push_back(k.index);
    return order;
}

const char* zone_layer_error(const std::vector<float>& zone, const std::vector<float>& density, bool has_zone, bool has_density) {
    if (has_zone) {
        for (const float v : zone) {
            if (!(v > -0.5f && v < 6.5f)) return "the zone_paint layer must hold 0 (nothing painted) or a BuildingZone value + 1 (1 Downtown .. 6 Historic)";
        }
    }
    if (has_density) {
        for (const float v : density) {
            if (!(v >= 0.0f && v <= 1.001f)) return "the density_paint layer must hold 0 (nothing painted) or a density in (0, 1]";
        }
    }
    return nullptr;
}

} // namespace

void register_city_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    registry.register_op({
        "city.generate_buildings",
        "City",
        "Fills the blocks and road sides of a street network with buildings: finds the blocks (large ones are cut by alleys), assigns them to districts or to the painted zones (zone_paint, density_paint layers), levels the ground of every lot, and solves each building with its rooms, doors, stairs, lifts, basement, attic and furniture. Lots steeper than max_slope_deg stay empty.",
        1,
        1,
        {
            {"seed", "Seed", "Deterministic city seed", int64_t{3030}},
            {"grid_unit_m", "Modular Grid Unit (m)", "Structural bay size matching MeshShade modular kit", 4.0},
            {"floor_height_m", "Floor Height (m)", "Story height in meters", 3.2},
            {"max_buildings", "Max Buildings", "Maximum buildings to place, spread evenly over all the blocks (1 to 20000; metadata city_max_buildings_clamped tells when the value was out of range)", int64_t{80}},
            {"lot_spacing_m", "Lot Spacing (m)", "Nominal parcel frontage spacing along streets", 22.0},
            {"setback_m", "Sidewalk Setback (m)", "Clearance from road edge to facade", 4.0},
            {"terrace_blocks", "Civil Block Terracing", "Smoothly flatten terrain inside urban city blocks", true},
            {"terrace_falloff_m", "Terrace Falloff (m)", "Distance over which block terracing fades in from the block edge (0 = hard edge)", 12.0},
            {"max_slope_deg", "Max Lot Slope (deg)", "A lot whose ground is steeper than this stays empty", 30.0},
            {"level_lots", "Level Lots", "Cut and fill the ground under every building to its ground floor, with retaining walls where the step is steep. Off: the building stands on its highest ground point, on a foundation that reaches the lowest one", true},
            {"excavate_basements", "Excavate Basements", "Lower the terrain nodes inside a building below its basement, so the ground surface does not cut through the cellar (needs level_lots; limited by the terrain resolution)", true},
            {"max_block_area_m2", "Max Block Area (m2)", "Larger blocks are cut in two by an alley, again and again", 24000.0},
            {"parking_lots", "Parking Lots", "Add open-air car parks on free ground of downtown, commercial and industrial blocks", true},
            {"basements", "Basements", "Allow basement levels", true},
            {"attics", "Attics", "Allow a usable level under pitched and mansard roofs", true},
            {"year", "Year", "Show the city as it was at this date: only buildings already built (0 = the whole city). A later year always contains the buildings of an earlier one", int64_t{0}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "city.generate_buildings requires Heightfield and CurveNetwork on input 0";
                return res;
            }
            const auto& in_hf = *inputs[0].heightfield;
            const auto& net = *inputs[0].curves;
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;
            const std::size_t n_cells = static_cast<std::size_t>(in_hf.width) * in_hf.height;
            if (in_hf.width < 2u || in_hf.height < 2u || hcol->size() < n_cells) {
                res.error = "city.generate_buildings requires a heightfield of at least 2x2 cells with a complete 'height' layer";
                return res;
            }
            auto mask = [&](const char* name) {
                std::string ignored;
                FloatColumnPtr col = in_hf.hybrid_layer(name) ? resolve_heightfield_cpu(in_hf, name, ctx, &res.pcie_download_bytes, &ignored) : nullptr;
                if (col && col->size() < n_cells) col.reset();
                return col;
            };
            const FloatColumnPtr road_mask = mask("road_mask"), water_mask = mask("water_mask");
            const FloatColumnPtr zone_paint = mask("zone_paint"), density_paint = mask("density_paint");
            {
                static const std::vector<float> none;
                if (const char* bad = zone_layer_error(zone_paint ? *zone_paint : none, density_paint ? *density_paint : none,
                                                       zone_paint != nullptr, density_paint != nullptr)) {
                    res.error = std::string("city.generate_buildings: ") + bad;
                    return res;
                }
            }

            auto number = [&](const char* name, double fallback, double lo, double hi) {
                const double v = param_f64(node, name, fallback);
                return static_cast<float>(std::clamp(std::isfinite(v) ? v : fallback, lo, hi));
            };
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 3030));
            const float grid_unit = number("grid_unit_m", 4.0, 2.0, 8.0);
            const float floor_h = number("floor_height_m", 3.2, 2.5, 5.0);
            const int64_t max_requested = param_i64(node, "max_buildings", 80);
            const std::size_t max_bldgs = static_cast<std::size_t>(std::clamp<int64_t>(max_requested, 1, kMaxBuildings));
            const float lot_spacing = number("lot_spacing_m", 22.0, 10.0, 80.0);
            const float setback = number("setback_m", 4.0, 1.5, 16.0);
            const bool do_terrace = param_bool(node, "terrace_blocks", true);
            const float terrace_falloff = number("terrace_falloff_m", 12.0, 0.0, 60.0);
            const float max_slope = number("max_slope_deg", 30.0, 1.0, 80.0);
            const bool level_lots = param_bool(node, "level_lots", true);
            const bool excavate = level_lots && param_bool(node, "excavate_basements", true);
            const float max_block_area = number("max_block_area_m2", 24000.0, 7000.0, 1.0e9);
            const bool want_parking = param_bool(node, "parking_lots", true);
            const uint32_t year = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "year", 0), 0, 9999));

            const GridSampler grid(in_hf);
            auto city = std::make_shared<CityLayout>();
            city->year = year;
            std::vector<float> heights = *hcol;
            std::vector<float> bldg_mask(n_cells, 0.0f), urban_mask(n_cells, 0.0f), park_mask(n_cells, 0.0f);

            // ---- City centre and radius, from the street nodes only: rail, highways and rivers span the whole map ----
            Vec3f city_center{in_hf.world_size_x * 0.5f, 0.0f, in_hf.world_size_z * 0.5f};
            float city_radius = in_hf.world_size_x * 0.35f;
            {
                std::vector<uint8_t> street_node(net.nodes.size(), 0u), surface_node(net.nodes.size(), 0u);
                bool any_street = false;
                for (const auto& e : net.edges) {
                    if (e.start_node >= net.nodes.size() || e.end_node >= net.nodes.size()) continue;
                    if (e.road_class == RoadClass::River || e.road_class == RoadClass::Rail || e.is_elevated || e.is_tunnel) continue;
                    surface_node[e.start_node] = surface_node[e.end_node] = 1u;
                    if (e.road_class == RoadClass::Avenue || e.road_class == RoadClass::Street || e.road_class == RoadClass::Alley) {
                        street_node[e.start_node] = street_node[e.end_node] = 1u;
                        any_street = true;
                    }
                }
                const std::vector<uint8_t>& hub_nodes = any_street ? street_node : surface_node;
                auto usable = [&](std::size_t i) { return hub_nodes[i] && std::isfinite(net.nodes[i].position.x) && std::isfinite(net.nodes[i].position.z); };
                double sum_x = 0.0, sum_z = 0.0;
                std::size_t hub_count = 0;
                for (std::size_t i = 0; i < net.nodes.size(); ++i) {
                    if (!usable(i)) continue;
                    sum_x += net.nodes[i].position.x;
                    sum_z += net.nodes[i].position.z;
                    ++hub_count;
                }
                if (hub_count > 0) {
                    city_center.x = static_cast<float>(sum_x / static_cast<double>(hub_count));
                    city_center.z = static_cast<float>(sum_z / static_cast<double>(hub_count));
                    city_radius = 120.0f;
                    for (std::size_t i = 0; i < net.nodes.size(); ++i) {
                        if (!usable(i)) continue;
                        const float dx = net.nodes[i].position.x - city_center.x, dz = net.nodes[i].position.z - city_center.z;
                        city_radius = std::max(city_radius, std::sqrt(dx * dx + dz * dz));
                    }
                }
                city_center.y = grid.bilinear(heights, city_center.x, city_center.z);
            }

            // ---- Districts and blocks ----
            city->districts = build_urban_districts(city_center, city_radius, seed);
            auto district_by_id = [&](uint32_t id) -> const UrbanDistrict& { return city->districts[id - 1u]; };
            auto zone_at = [&](float x, float z, BuildingZone fallback) {
                const float v = zone_paint ? (*zone_paint)[grid.nearest(x, z)] : 0.0f;
                return v > 0.5f ? static_cast<BuildingZone>(static_cast<int>(std::lround(v)) - 1) : fallback;
            };
            auto density_at = [&](float x, float z, const UrbanDistrict& d) {
                const float v = density_paint ? (*density_paint)[grid.nearest(x, z)] : 0.0f;
                return v > 0.0f ? v / kUsualDensity : d.density;
            };
            std::vector<BlockPlan> blocks = extract_city_blocks(net, max_block_area, kAlleyWidthM, city->alleys);

            bool has_park_block = false;
            std::size_t painted_blocks = 0;
            for (auto& plan : blocks) {
                CityBlock& blk = plan.block;
                const auto& dist = classify_district(city->districts, blk.centroid.x, blk.centroid.z);
                blk.district_id = dist.id;
                blk.zone = dist.zone;
                if (zone_paint) {
                    std::size_t inside = 0, votes[7] = {};
                    const Bounds2 r(blk.polygon);
                    grid.for_nodes(r.min_x, r.max_x, r.min_z, r.max_z, [&](std::size_t i, float x, float z) {
                        if (!point_in_poly_xz(x, z, blk.polygon)) return;
                        ++inside;
                        ++votes[std::lround((*zone_paint)[i])];
                    });
                    const std::size_t top = static_cast<std::size_t>(std::max_element(votes + 1, votes + 7) - votes);
                    if (votes[top] * 2 > inside) {
                        blk.zone = static_cast<BuildingZone>(top - 1);
                        ++painted_blocks;
                    }
                }
                blk.is_park = blk.zone == BuildingZone::Park;
                has_park_block = has_park_block || blk.is_park;
            }
            if (!has_park_block && blocks.size() >= 4) {
                CityBlock* best_park = nullptr;
                float best_d = std::numeric_limits<float>::max();
                for (auto& plan : blocks) {
                    CityBlock& blk = plan.block;
                    if (zone_at(blk.centroid.x, blk.centroid.z, BuildingZone::Park) != BuildingZone::Park) continue; // Painted as something else
                    const float dx = blk.centroid.x - city_center.x, dz = blk.centroid.z - city_center.z;
                    const float d = std::sqrt(dx * dx + dz * dz);
                    if (d > 55.0f && d < best_d) { best_d = d; best_park = &blk; }
                }
                if (best_park) {
                    best_park->zone = BuildingZone::Park;
                    best_park->is_park = true;
                }
            }

            // ---- Terracing and ground masks of the blocks ----
            for (auto& plan : blocks) {
                CityBlock& blk = plan.block;
                float sum_y = 0.0f;
                for (const auto& p : blk.polygon) sum_y += grid.bilinear(heights, p.x, p.z);
                blk.target_elevation = sum_y / static_cast<float>(blk.polygon.size());
                const bool core = blk.zone == BuildingZone::Downtown || blk.zone == BuildingZone::Historic;
                const bool works = blk.zone == BuildingZone::Industrial || blk.zone == BuildingZone::Commercial;
                const float terrace_k = core ? 0.68f : works ? 0.58f : 0.25f;
                const Bounds2 r(blk.polygon);
                grid.for_nodes(r.min_x, r.max_x, r.min_z, r.max_z, [&](std::size_t i, float x, float z) {
                    if (!point_in_poly_xz(x, z, blk.polygon)) return;
                    if (water_mask && (*water_mask)[i] > 0.05f) return;
                    if (blk.is_park) park_mask[i] = 1.0f;
                    else if (core || works) urban_mask[i] = std::max(urban_mask[i], core ? 0.95f : 0.72f);
                    if (!do_terrace) return;
                    // Fades out towards the streets, so the terrace never leaves a cliff along them
                    const float rm = road_mask ? (*road_mask)[i] : 0.0f;
                    if (rm >= 0.25f) return;
                    float blend = terrace_k * (1.0f - rm * 4.0f);
                    if (terrace_falloff > 0.0f) blend *= smooth01((distance_to_polygon_edge_xz(x, z, blk.polygon) - 4.0f) / terrace_falloff);
                    heights[i] = heights[i] * (1.0f - blend) + blk.target_elevation * blend;
                });
            }

            // ---- Every lot of the city, before max_buildings is applied ----
            std::vector<Site> sites;
            FootprintGrid lots;
            std::size_t rejected_slope = 0;
            uint32_t attempt = 0;
            for (const auto& alley : city->alleys) {
                const Vec3f &a = alley.samples.front(), &b = alley.samples.back();
                const float dx = b.x - a.x, dz = b.z - a.z;
                lots.add(make_footprint(oriented_rect((a + b) * 0.5f, std::atan2(dz, dx), std::sqrt(dx * dx + dz * dz), alley.width_m)));
            }

            // Street, water, park or the edge of the map
            auto blocked_at = [&](float x, float z) {
                if (x < 8.0f || x > in_hf.world_size_x - 8.0f || z < 8.0f || z > in_hf.world_size_z - 8.0f) return true;
                const std::size_t i = grid.cell(x, z);
                if (road_mask && (*road_mask)[i] > 0.22f) return true;
                if (water_mask && (*water_mask)[i] > 0.08f) return true;
                return park_mask[i] > 0.35f || zone_at(x, z, BuildingZone::Residential) == BuildingZone::Park;
            };
            auto rect_blocked = [&](const std::vector<Vec3f>& ring) {
                auto lerp2 = [&](float u, float v) {
                    const Vec3f a = ring[0] + (ring[1] - ring[0]) * u, b = ring[3] + (ring[2] - ring[3]) * u;
                    return a + (b - a) * v;
                };
                for (const float u : {0.05f, 0.35f, 0.65f, 0.95f}) {
                    for (const float v : {0.05f, 0.35f, 0.65f, 0.95f}) {
                        const Vec3f p = lerp2(u, v);
                        if (blocked_at(p.x, p.z)) return true;
                    }
                }
                return false;
            };
            auto too_steep = [&](const std::vector<Vec3f>& ring) {
                if (ground_slope_deg(grid, heights, ring) <= max_slope) return false;
                ++rejected_slope;
                return true;
            };
            StyleInput style;
            style.seed = seed;
            style.grid = grid_unit;
            style.floor_height = floor_h;
            style.basements = param_bool(node, "basements", true);
            style.attics = param_bool(node, "attics", true);
            // Fills in what depends on the place; false when the lot stays empty because of a low density
            auto start_site = [&](Site& s, const Vec3f& at, const UrbanDistrict& district) {
                s.number = ++attempt;
                const float density = density_at(at.x, at.z, district);
                const float dx = at.x - city_center.x, dz = at.z - city_center.z;
                style.district = &district;
                style.density = density;
                style.number = s.number;
                style.hub_t = std::clamp(1.0f - std::sqrt(dx * dx + dz * dz) / std::max(120.0f, city_radius * 0.55f), 0.0f, 1.0f);
                return hash_unit_f32(seed, s.number, 11u) < 0.3f + 0.75f * density;
            };
            auto finish_parcel = [](Site& s, float width, float depth) {
                CityParcel& p = s.parcel;
                p.block_id = s.b.block_id;
                p.district_id = s.b.district_id;
                p.zone = s.b.zone;
                p.center = s.b.center;
                p.yaw_rad = s.b.yaw_rad;
                p.width_m = width;
                p.depth_m = depth;
                p.is_corner = s.b.is_corner;
            };

            auto try_lot = [&](const Vec3f& road_pt, float face_x, float face_z, float road_half_w, BuildingZone zone, uint32_t district_id,
                               uint32_t block_id, int corner) { // corner: 0 none, 1 at local +X, -1 at local -X
                Site s;
                BuildingSpec& b = s.b;
                const Vec3f probe{road_pt.x - face_x * (road_half_w + setback + 6.0f), 0.0f, road_pt.z - face_z * (road_half_w + setback + 6.0f)};
                b.zone = zone_at(probe.x, probe.z, zone);
                if (b.zone == BuildingZone::Park) return;
                b.district_id = district_id;
                b.block_id = block_id;
                b.is_corner = corner != 0;
                b.corner_vertex = corner; // Turned into a vertex once the outline is known
                b.center = probe;
                if (!start_site(s, probe, district_by_id(district_id))) return;
                choose_style(b, style);
                // Local +Z = (-sin(yaw), cos(yaw)) faces the street.
                b.yaw_rad = std::atan2(-face_x, face_z);
                const float offset = road_half_w + setback + b.depth_m * 0.5f;
                b.center = {road_pt.x - face_x * offset, 0.0f, road_pt.z - face_z * offset};
                // A frontage that does not fit between its neighbours is narrowed bay by bay.
                const float min_width = b.zone == BuildingZone::Industrial ? 16.0f : b.zone == BuildingZone::Residential ? 8.0f : 12.0f;
                Footprint fp = make_footprint(lot_ring(b));
                while (lots.overlaps(fp)) {
                    b.width_m -= grid_unit;
                    if (b.width_m < min_width - 0.51f * grid_unit) return;
                    fp = make_footprint(lot_ring(b));
                }
                if (rect_blocked(fp.ring) || too_steep(fp.ring)) return;
                finish_parcel(s, b.width_m + 2.0f, b.depth_m + 2.0f);
                s.parcel.has_courtyard = b.shape == BuildingFootprintShape::UShapeCourtyard;
                if (road_half_w > 0.1f) {
                    s.has_prop = true;
                    s.prop = {road_pt.x - face_x * (road_half_w + 0.65f), 0.0f, road_pt.z - face_z * (road_half_w + 0.65f)};
                }
                lots.add(std::move(fp));
                sites.push_back(std::move(s));
            };

            // Wall-to-wall lots around historic and commercial blocks
            std::unordered_set<uint32_t> wall_to_wall;
            const float lot_depth = std::max(11.2f, grid_unit * 2.0f + 0.4f);
            for (const auto& plan : blocks) {
                const CityBlock& blk = plan.block;
                if (blk.is_park || blk.area_m2 < 1800.0f) continue;
                if (blk.zone != BuildingZone::Historic && blk.zone != BuildingZone::Commercial) continue;
                std::vector<float> ring_d(blk.polygon.size());
                for (std::size_t e = 0; e < ring_d.size(); ++e) ring_d[e] = plan.is_alley[e] ? plan.clearance[e] : std::max(5.8f, plan.clearance[e] + 0.3f);
                const auto outer = offset_polygon_xz(blk.polygon, ring_d);
                const auto inner = outer.empty() ? outer : offset_polygon_xz(outer, lot_depth);
                if (inner.empty()) continue;
                uint32_t placed_here = 0;
                const std::size_t m = outer.size();
                for (std::size_t i = 0; i < m; ++i) {
                    const Vec3f &o0 = outer[i], &o1 = outer[(i + 1) % m], &i0 = inner[i], &i1 = inner[(i + 1) % m];
                    const float olen = std::sqrt((o1.x - o0.x) * (o1.x - o0.x) + (o1.z - o0.z) * (o1.z - o0.z));
                    const float ilen = std::sqrt((i1.x - i0.x) * (i1.x - i0.x) + (i1.z - i0.z) * (i1.z - i0.z));
                    if (olen < 10.0f || ilen < 4.0f) continue;
                    const int segs = std::max(1, static_cast<int>(std::round(olen / 19.0f)));
                    for (int k = 0; k < segs; ++k) {
                        const float t0 = static_cast<float>(k) / static_cast<float>(segs), t1 = static_cast<float>(k + 1) / static_cast<float>(segs);
                        // Counter-clockwise, edge 0 on the street
                        std::vector<Vec3f> lot = {o0 + (o1 - o0) * t0, o0 + (o1 - o0) * t1, i0 + (i1 - i0) * t1, i0 + (i1 - i0) * t0};
                        for (auto& p : lot) p.y = 0.0f;
                        if (signed_area_xz(lot) < 55.0f || !is_convex_xz(lot)) continue;
                        const float ex = lot[1].x - lot[0].x, ez = lot[1].z - lot[0].z, flen = std::sqrt(ex * ex + ez * ez);
                        const float face_x = ez / flen, face_z = -ex / flen;
                        bool blocked = false;
                        for (const float u : {0.08f, 0.3f, 0.5f, 0.7f, 0.92f}) {
                            const Vec3f front = lot[0] + (lot[1] - lot[0]) * u, back = lot[3] + (lot[2] - lot[3]) * u;
                            for (const Vec3f& p : {Vec3f{front.x - face_x * 1.5f, 0, front.z - face_z * 1.5f}, (front + back) * 0.5f,
                                                   Vec3f{back.x + face_x * 1.5f, 0, back.z + face_z * 1.5f}}) {
                                blocked = blocked || p.x < 4.0f || p.x > in_hf.world_size_x - 4.0f || p.z < 4.0f || p.z > in_hf.world_size_z - 4.0f ||
                                          (road_mask && grid.bilinear(*road_mask, p.x, p.z) > 0.5f) ||
                                          (water_mask && grid.bilinear(*water_mask, p.x, p.z) > 0.3f) || park_mask[grid.cell(p.x, p.z)] > 0.35f ||
                                          zone_at(p.x, p.z, blk.zone) == BuildingZone::Park;
                            }
                        }
                        if (blocked) continue;
                        Site s;
                        BuildingSpec& b = s.b;
                        const Vec3f mid = (lot[0] + lot[1] + lot[2] + lot[3]) * 0.25f;
                        b.zone = zone_at(mid.x, mid.z, blk.zone);
                        if (b.zone != BuildingZone::Historic && b.zone != BuildingZone::Commercial) continue;
                        b.district_id = blk.district_id;
                        b.block_id = blk.id;
                        b.shape = BuildingFootprintShape::Polygonal;
                        b.is_corner = k == 0 || k + 1 == segs;
                        b.center = mid;
                        if (!start_site(s, mid, district_by_id(blk.district_id))) continue;
                        choose_style(b, style);
                        b.corner_vertex = k == 0 ? 0 : k + 1 == segs ? 1 : -1;
                        b.yaw_rad = std::atan2(-face_x, face_z);
                        b.width_m = flen;
                        b.depth_m = lot_depth;
                        b.footprint_polygon = lot;
                        Footprint fp = make_footprint(lot, blk.id);
                        if (lots.overlaps(fp) || too_steep(fp.ring)) continue;
                        finish_parcel(s, flen, lot_depth);
                        s.parcel.has_courtyard = true;
                        s.parcel.polygon = lot;
                        s.has_prop = true;
                        s.prop = {(lot[0].x + lot[1].x) * 0.5f + face_x * 1.4f, 0.0f, (lot[0].z + lot[1].z) * 0.5f + face_z * 1.4f};
                        lots.add(std::move(fp));
                        sites.push_back(std::move(s));
                        ++placed_here;
                    }
                }
                if (placed_here >= 3u) wall_to_wall.insert(blk.id);
            }

            // Detached buildings around the other blocks
            for (const auto& plan : blocks) {
                const CityBlock& blk = plan.block;
                if (blk.is_park || wall_to_wall.count(blk.id)) continue;
                const float spacing = blk.zone == BuildingZone::Downtown || blk.zone == BuildingZone::Historic ? std::min(lot_spacing, 15.5f)
                                    : blk.zone == BuildingZone::Industrial ? std::max(lot_spacing, 26.0f) : lot_spacing;
                const std::size_t m = blk.polygon.size();
                for (std::size_t i = 0; i < m; ++i) {
                    const Vec3f &p0 = blk.polygon[i], &p1 = blk.polygon[(i + 1) % m];
                    const float dx = p1.x - p0.x, dz = p1.z - p0.z, elen = std::sqrt(dx * dx + dz * dz);
                    if (elen < 14.0f) continue;
                    const float half_w = plan.is_alley[i] ? plan.clearance[i] : std::max(6.2f, plan.clearance[i]);
                    const int slots = std::max(1, static_cast<int>(elen / spacing));
                    for (int k = 0; k < slots; ++k) {
                        const float t = (static_cast<float>(k) + 0.5f) / static_cast<float>(slots);
                        // Local +X runs against the edge.
                        try_lot(p0 + (p1 - p0) * t, dz / elen, -dx / elen, half_w, blk.zone, blk.district_id, blk.id, k == 0 ? 1 : k + 1 == slots ? -1 : 0);
                    }
                }
            }

            // Car parks take the free lots next to the street, then room inside the block.
            if (want_parking) {
                for (const auto& plan : blocks) {
                    const CityBlock& blk = plan.block;
                    if (blk.is_park || blk.area_m2 < 2500.0f || blk.zone == BuildingZone::Residential || blk.zone == BuildingZone::Historic) continue;
                    if (hash_unit_f32(seed, blk.id, 81u) > 0.55f) continue;
                    const std::size_t m = blk.polygon.size();
                    bool done = false;
                    auto try_parking = [&](const Vec3f& at, float face_x, float face_z, float offset) {
                        for (const float width : {30.0f, 22.5f, 15.0f}) {
                            ParkingLot lot;
                            lot.width_m = width;
                            lot.depth_m = 16.0f;
                            lot.yaw_rad = std::atan2(-face_x, face_z);
                            const float back = offset + lot.depth_m * 0.5f;
                            lot.center = {at.x - face_x * back, 0.0f, at.z - face_z * back};
                            auto ring = oriented_rect(lot.center, lot.yaw_rad, lot.width_m, lot.depth_m);
                            Footprint fp = make_footprint(ring);
                            if (lots.overlaps(fp) || rect_blocked(ring) || ground_slope_deg(grid, heights, ring) > std::min(max_slope, 14.0f)) continue;
                            lot.id = static_cast<uint32_t>(city->parking_lots.size()) + 1u;
                            lot.block_id = blk.id;
                            lot.stall_count = 2u * static_cast<uint32_t>(width / 2.5f);
                            lots.add(std::move(fp));
                            city->parking_lots.push_back(lot);
                            done = true;
                            return;
                        }
                    };
                    for (std::size_t i = 0; i < m && !done; ++i) {
                        const Vec3f &p0 = blk.polygon[i], &p1 = blk.polygon[(i + 1) % m];
                        const float dx = p1.x - p0.x, dz = p1.z - p0.z, elen = std::sqrt(dx * dx + dz * dz);
                        for (float t = 20.0f; t < elen - 20.0f && !done; t += 8.0f) {
                            try_parking(p0 + (p1 - p0) * (t / elen), dz / elen, -dx / elen, plan.clearance[i] + 1.0f);
                        }
                    }
                    if (!done && point_in_poly_xz(blk.centroid.x, blk.centroid.z, blk.polygon)) {
                        const float dx = blk.polygon[1].x - blk.polygon[0].x, dz = blk.polygon[1].z - blk.polygon[0].z, l = std::max(1e-3f, std::sqrt(dx * dx + dz * dz));
                        try_parking({blk.centroid.x + dz / l * 8.0f, 0.0f, blk.centroid.z - dx / l * 8.0f}, dz / l, -dx / l, 0.0f);
                    }
                }
            }

            // Buildings in the heart of the blocks
            for (const auto& plan : blocks) {
                const CityBlock& blk = plan.block;
                if (blk.is_park || blk.area_m2 < 2000.0f) continue;
                const std::size_t m = blk.polygon.size();
                for (std::size_t i = 0; i < m; ++i) {
                    const Vec3f mid = (blk.polygon[i] + blk.polygon[(i + 1) % m]) * 0.5f;
                    const float dx = mid.x - blk.centroid.x, dz = mid.z - blk.centroid.z, l = std::max(1e-4f, std::sqrt(dx * dx + dz * dz));
                    const float ix = blk.centroid.x + dx * 0.48f, iz = blk.centroid.z + dz * 0.48f;
                    if (!point_in_poly_xz(ix, iz, blk.polygon)) continue;
                    try_lot({ix + dx / l * (setback + 6.5f), 0.0f, iz + dz / l * (setback + 6.5f)}, dx / l, dz / l, 0.0f, blk.zone, blk.district_id, blk.id, 0);
                }
                if (blk.zone == BuildingZone::Downtown || blk.zone == BuildingZone::Industrial || blk.area_m2 > 5500.0f) {
                    const float dx = blk.polygon[1].x - blk.polygon[0].x, dz = blk.polygon[1].z - blk.polygon[0].z, l = std::max(1e-4f, std::sqrt(dx * dx + dz * dz));
                    try_lot({blk.centroid.x + dz / l * (setback + 6.5f), 0.0f, blk.centroid.z - dx / l * (setback + 6.5f)}, dz / l, -dx / l, 0.0f, blk.zone,
                            blk.district_id, blk.id, 0);
                }
            }

            // Both sides of every road, for the streets that enclose no block
            for (const auto& edge : net.edges) {
                if (edge.is_bridge || edge.is_elevated || edge.is_tunnel || edge.road_class == RoadClass::River || edge.road_class == RoadClass::Rail ||
                    edge.samples.size() < 2) continue;
                const float edge_len = edge.compute_length();
                if (edge_len < lot_spacing * 0.9f) continue;
                const int slots = std::max(1, static_cast<int>(edge_len / lot_spacing));
                for (int k = 0; k < slots; ++k) {
                    const float t = (static_cast<float>(k) + 0.5f) / static_cast<float>(slots);
                    const std::size_t seg = std::min<std::size_t>(static_cast<std::size_t>(t * static_cast<float>(edge.samples.size() - 1)), edge.samples.size() - 2);
                    const Vec3f &p0 = edge.samples[seg], &p1 = edge.samples[seg + 1];
                    const Vec3f road_pt = (p0 + p1) * 0.5f;
                    const float dx = p1.x - p0.x, dz = p1.z - p0.z, len = std::sqrt(dx * dx + dz * dz);
                    if (!(len > 1e-4f)) continue;
                    for (const float side : {-1.0f, 1.0f}) {
                        const float face_x = dz / len * side, face_z = -dx / len * side;
                        const auto& dist = classify_district(city->districts, road_pt.x - face_x * 16.0f, road_pt.z - face_z * 16.0f);
                        try_lot(road_pt, face_x, face_z, edge.total_width() * 0.5f, dist.zone, dist.id, 0u, 0);
                    }
                }
            }

            // ---- Share max_buildings between the blocks ----
            const std::size_t site_count = sites.size();
            if (sites.size() > max_bldgs) {
                std::vector<std::size_t> order = spread_order(sites, seed);
                order.resize(max_bldgs);
                std::sort(order.begin(), order.end());
                std::vector<Site> kept;
                kept.reserve(max_bldgs);
                for (const std::size_t i : order) kept.push_back(std::move(sites[i]));
                sites = std::move(kept);
            }
            {
                std::unordered_set<uint32_t> built;
                for (const auto& s : sites) built.insert(s.b.block_id);
                auto& pk = city->parking_lots;
                pk.erase(std::remove_if(pk.begin(), pk.end(), [&](const ParkingLot& p) { return !built.count(p.block_id); }), pk.end());
            }
            lots = FootprintGrid{};
            for (std::size_t i = 0; i < sites.size(); ++i) {
                Site& s = sites[i];
                s.b.id = s.b.parcel_id = s.parcel.id = static_cast<uint32_t>(i) + 1u;
                lots.add(make_footprint(lot_ring(s.b), s.b.shape == BuildingFootprintShape::Polygonal ? s.b.block_id : 0u));
            }
            for (const auto& alley : city->alleys) {
                const Vec3f &a = alley.samples.front(), &b = alley.samples.back();
                const float dx = b.x - a.x, dz = b.z - a.z;
                lots.add(make_footprint(oriented_rect((a + b) * 0.5f, std::atan2(dz, dx), std::sqrt(dx * dx + dz * dz), alley.width_m)));
            }
            for (const auto& p : city->parking_lots) lots.add(make_footprint(oriented_rect(p.center, p.yaw_rad, p.width_m, p.depth_m)));

            // ---- Landmark tower and civic buildings ----
            {
                Site* tallest = nullptr;
                for (auto& s : sites) {
                    if (s.b.zone == BuildingZone::Downtown && s.b.floors >= 5u && (!tallest || s.b.floors > tallest->b.floors)) tallest = &s;
                }
                if (tallest) {
                    BuildingSpec& b = tallest->b;
                    b.is_landmark = true;
                    b.floors = std::max(b.floors + 4u, 18u);
                    b.shape = BuildingFootprintShape::SteppedTower;
                    b.roof_style = RoofStyle::FlatParapet;
                    b.setback_floors = 5u;
                    b.facade_material = "glass";
                    b.construction_year = std::max(b.construction_year, 1968u);
                }
            }
            uint32_t civic_count = 0;
            auto snap = [&](float v) { return static_cast<float>(std::max(2, static_cast<int>(std::round(v / grid_unit)))) * grid_unit; };
            // Gives `kind` to the first candidate that can be enlarged to the wanted size, else to the first one that can
            // hold it at all. The final footprint always clears streets, water, parks and every neighbour.
            auto promote = [&](CivicLandmarkKind kind, std::vector<std::size_t> candidates, float min_w, float min_d, uint32_t floors, uint32_t built,
                               RoofStyle roof, const char* material) {
                for (int round = 0; round < 3; ++round) {
                    for (const std::size_t si : candidates) {
                        const BuildingSpec& old = sites[si].b;
                        const float base_w = snap(old.width_m), base_d = snap(old.depth_m);
                        const float want_w = snap(std::max(old.width_m, min_w)), want_d = snap(std::max(old.depth_m, min_d));
                        std::vector<std::pair<float, float>> sizes;
                        if (round == 0) sizes = {{want_w, want_d}};
                        else if (round == 1) sizes = {{want_w, base_d}, {base_w, want_d}};
                        else sizes = {{base_w, base_d}, {base_w - grid_unit, base_d}, {base_w - grid_unit, base_d - grid_unit}, {base_w - 2.0f * grid_unit, base_d - grid_unit}};
                        for (const auto& [w, d] : sizes) {
                            if (w < 2.0f * grid_unit || d < 2.0f * grid_unit || w * d < 60.0f) continue;
                            BuildingSpec b = old;
                            b.shape = BuildingFootprintShape::Rectangular;
                            b.footprint_polygon.clear();
                            b.width_m = w;
                            b.depth_m = d;
                            // The facade keeps its line on the street.
                            Vec3f front = old.local_to_world({0.0f, 0.0f, old.depth_m * 0.5f});
                            b.center = {front.x + std::sin(old.yaw_rad) * d * 0.5f, 0.0f, front.z - std::cos(old.yaw_rad) * d * 0.5f};
                            Footprint fp = make_footprint(lot_ring(b));
                            if (lots.overlaps(fp, si) || rect_blocked(fp.ring) || ground_slope_deg(grid, heights, fp.ring) > max_slope) continue;
                            b.civic_kind = kind;
                            b.is_landmark = true;
                            b.floors = floors;
                            b.construction_year = built;
                            b.roof_style = roof;
                            b.facade_material = material;
                            b.setback_floors = 0u;
                            b.corner_vertex = 0;
                            b.basement_floors = 0u;
                            b.has_attic = b.has_balconies = b.has_dormers = b.has_corner_turret = b.has_ground_arcades = false;
                            lots.replace(si, std::move(fp));
                            Site& s = sites[si];
                            s.b = std::move(b);
                            finish_parcel(s, s.b.width_m + 2.0f, s.b.depth_m + 2.0f);
                            s.parcel.polygon.clear();
                            s.parcel.has_courtyard = false;
                            ++civic_count;
                            return;
                        }
                    }
                }
            };
            auto candidates = [&](auto&& accept, auto&& score) {
                std::vector<std::pair<float, std::size_t>> found;
                for (std::size_t i = 0; i < sites.size(); ++i) {
                    const BuildingSpec& b = sites[i].b;
                    if (b.is_landmark || !accept(b)) continue;
                    // A wall-to-wall lot is the last choice: its neighbours leave it little room.
                    found.push_back({score(b) + (b.shape == BuildingFootprintShape::Polygonal ? 1.0e6f : 0.0f), i});
                }
                std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                std::vector<std::size_t> out;
                for (const auto& f : found) out.push_back(f.second);
                return out;
            };
            auto by_area = [](const BuildingSpec& b) { return -b.width_m * b.depth_m; };
            auto hub_distance = [&](const BuildingSpec& b) {
                const float dx = b.center.x - city_center.x, dz = b.center.z - city_center.z;
                return std::sqrt(dx * dx + dz * dz);
            };
            float station_x = city_center.x, station_z = city_center.z + 180.0f;
            const auto it_rx = inputs[0].metadata.find("rail_station_x"), it_rz = inputs[0].metadata.find("rail_station_z");
            if (it_rx != inputs[0].metadata.end() && it_rz != inputs[0].metadata.end()) {
                try {
                    const float rx = std::stof(it_rx->second), rz = std::stof(it_rz->second);
                    if (std::isfinite(rx) && std::isfinite(rz)) {
                        station_x = rx;
                        station_z = rz;
                    }
                } catch (const std::exception&) {
                    // Not a number: the default place is kept.
                }
            }
            promote(CivicLandmarkKind::Cathedral,
                    candidates([](const BuildingSpec& b) { return b.zone == BuildingZone::Historic || b.zone == BuildingZone::Downtown; }, by_area),
                    18.0f, 24.0f, 6u, 1765u, RoofStyle::Gable, "concrete");
            promote(CivicLandmarkKind::TrainStation, candidates([](const BuildingSpec&) { return true; }, [&](const BuildingSpec& b) {
                        const float dx = b.center.x - station_x, dz = b.center.z - station_z;
                        return std::sqrt(dx * dx + dz * dz);
                    }), 24.0f, 16.0f, 3u, 1896u, RoofStyle::Hip, "brick");
            promote(CivicLandmarkKind::Stadium, candidates([&](const BuildingSpec& b) {
                        return (b.zone == BuildingZone::Industrial || b.zone == BuildingZone::Commercial) && hub_distance(b) > 110.0f;
                    }, by_area), 28.0f, 22.0f, 3u, 1976u, RoofStyle::FlatParapet, "concrete");
            promote(CivicLandmarkKind::ConstructionSite,
                    candidates([](const BuildingSpec& b) { return b.zone == BuildingZone::Downtown || b.zone == BuildingZone::Commercial; }, hub_distance),
                    16.0f, 16.0f, 6u, 2024u, RoofStyle::FlatParapet, "concrete");

            for (const auto& s : sites) city->parcels.push_back(s.parcel);
            if (year != 0u) {
                sites.erase(std::remove_if(sites.begin(), sites.end(), [&](const Site& s) { return s.b.construction_year > year; }), sites.end());
                if (year < 1955u) city->parking_lots.clear();
                civic_count = static_cast<uint32_t>(std::count_if(sites.begin(), sites.end(), [](const Site& s) { return s.b.civic_kind != CivicLandmarkKind::None; }));
            }

            // ---- Ground of the lots ----
            for (auto& s : sites) {
                const int corner = s.b.corner_vertex;
                prepare_building_shell(s.b, grid_unit);
                if (s.b.shape == BuildingFootprintShape::Polygonal) continue;
                s.b.corner_vertex = corner == 0 || s.b.shape == BuildingFootprintShape::Cylindrical ? -1 : street_corner_vertex(s.b, corner > 0);
            }
            struct Pad {
                std::vector<Vec3f> ring;
                float level = 0.0f; // Of the ground
                uint32_t building = 0;
                std::vector<uint8_t> walled; // Per edge
                float cellar_y = 1e9f;
            };
            std::vector<Pad> pads;
            const std::vector<float> natural = heights;
            constexpr float kApronM = 1.4f, kBlendM = 4.5f;
            for (auto& s : sites) {
                BuildingSpec& b = s.b;
                Pad pad;
                pad.ring = world_outline(b);
                pad.building = b.id;
                float highest = -1e9f, front = 0.0f;
                if (level_lots) {
                    // The door is at one end of the facade: on a sloping street the average along it would leave a step.
                    const Vec3f door = street_door_position(b, grid_unit), out = b.local_to_world({0.0f, 0.0f, 1.0f}) - b.center;
                    for (const float reach : {0.0f, 0.7f, 1.4f}) front += grid.bilinear(natural, door.x + out.x * reach, door.z + out.z * reach) / 3.0f;
                    pad.level = front;
                } else {
                    const Bounds2 r(pad.ring);
                    grid.for_nodes(r.min_x - grid.cell_x, r.max_x + grid.cell_x, r.min_z - grid.cell_z, r.max_z + grid.cell_z,
                                   [&](std::size_t i, float x, float z) {
                                       if (point_in_poly_xz(x, z, pad.ring)) highest = std::max(highest, natural[i]);
                                   });
                    for (std::size_t e = 0; e < pad.ring.size(); ++e) {
                        const Vec3f a = pad.ring[e], d = pad.ring[(e + 1) % pad.ring.size()] - pad.ring[e];
                        const int steps = std::max(1, static_cast<int>(std::sqrt(d.x * d.x + d.z * d.z)));
                        for (int k = 0; k < steps; ++k) {
                            const Vec3f p = a + d * (static_cast<float>(k) / static_cast<float>(steps));
                            highest = std::max(highest, grid.bilinear(natural, p.x, p.z));
                        }
                    }
                    pad.level = highest;
                }
                b.center.y = pad.level + kFloorAboveGroundM;
                for (auto& p : b.footprint_polygon) p.y = b.center.y;
                CityParcel& parcel = city->parcels[b.parcel_id - 1u];
                parcel.center.y = b.center.y;
                for (auto& p : parcel.polygon) p.y = b.center.y;
                pads.push_back(std::move(pad));
            }
            const std::size_t building_pads = pads.size();
            for (auto& p : city->parking_lots) {
                Pad pad;
                pad.ring = oriented_rect(p.center, p.yaw_rad, p.width_m, p.depth_m);
                for (const auto& c : pad.ring) pad.level += grid.bilinear(natural, c.x, c.z) * 0.25f;
                p.center.y = pad.level + 0.05f;
                pads.push_back(std::move(pad));
            }
            auto free_ground = [&](std::size_t i) {
                return (!road_mask || (*road_mask)[i] < 0.25f) && (!water_mask || (*water_mask)[i] < 0.05f);
            };
            {
                std::vector<uint32_t> owner(n_cells, 0u); // Pad whose footprint covers the node, + 1
                for (std::size_t k = 0; k < pads.size(); ++k) {
                    const Bounds2 r(pads[k].ring);
                    grid.for_nodes(r.min_x, r.max_x, r.min_z, r.max_z, [&](std::size_t i, float x, float z) {
                        if (point_in_poly_xz(x, z, pads[k].ring)) owner[i] = static_cast<uint32_t>(k) + 1u;
                    });
                }
                std::vector<float> weight(n_cells, 0.0f), target(n_cells, 0.0f), nearest(n_cells, 1e9f);
                for (std::size_t k = 0; k < pads.size(); ++k) {
                    Pad& pad = pads[k];
                    const std::size_t n = pad.ring.size();
                    pad.walled.assign(n, 0u);
                    const bool leveled = level_lots || k >= building_pads;
                    if (!leveled) continue;
                    if (level_lots) {
                        for (std::size_t e = 0; e < n; ++e) {
                            const Vec3f &a = pad.ring[e], &c = pad.ring[(e + 1) % n];
                            const float ex = c.x - a.x, ez = c.z - a.z, el = std::sqrt(ex * ex + ez * ez);
                            if (el < 3.0f) continue;
                            const float nx = ez / el, nz = -ex / el;
                            float step = 0.0f;
                            bool clear = true;
                            Vec3f ends[2];
                            for (int q = 0; q < 3; ++q) {
                                const float u = 0.1f + 0.4f * static_cast<float>(q);
                                const Vec3f p{a.x + ex * u + nx * (kApronM + kBlendM), 0.0f, a.z + ez * u + nz * (kApronM + kBlendM)};
                                step += (grid.bilinear(natural, p.x, p.z) - pad.level) / 3.0f;
                                for (const float reach : {kApronM, kApronM + kBlendM}) {
                                    const std::size_t i = grid.nearest(a.x + ex * u + nx * reach, a.z + ez * u + nz * reach);
                                    clear = clear && free_ground(i) && (owner[i] == 0u || owner[i] == k + 1u);
                                }
                            }
                            if (!clear || std::abs(step) < kBlendM * 0.55f) continue;
                            RetainingWall wall;
                            wall.building_id = pad.building;
                            float top[2] = {}, low = pad.level;
                            for (int q = 0; q < 2; ++q) {
                                const float along = q == 0 ? -kApronM : el + kApronM;
                                ends[q] = {a.x + ex / el * along + nx * kApronM, 0.0f, a.z + ez / el * along + nz * kApronM};
                                const float ground = grid.bilinear(natural, ends[q].x + nx * grid.cell_x, ends[q].z + nz * grid.cell_z);
                                top[q] = std::max(ground, pad.level) + 0.2f;
                                low = std::min(low, ground);
                            }
                            wall.start = {ends[0].x, top[0], ends[0].z};
                            wall.end = {ends[1].x, top[1], ends[1].z};
                            wall.bottom_y = low - 0.6f;
                            city->retaining_walls.push_back(wall);
                            pad.walled[e] = 1u;
                        }
                    }
                    const Bounds2 r(pad.ring);
                    const float reach = kApronM + kBlendM;
                    grid.for_nodes(r.min_x - reach, r.max_x + reach, r.min_z - reach, r.max_z + reach, [&](std::size_t i, float x, float z) {
                        if (owner[i] != 0u && owner[i] != k + 1u) return;
                        std::size_t edge = 0;
                        const float d = owner[i] == k + 1u ? 0.0f : distance_to_polygon_edge_xz(x, z, pad.ring, &edge);
                        float w = 1.0f - smooth01((d - kApronM) / kBlendM);
                        if (d > kApronM && pad.walled[edge]) w = 0.0f;
                        w *= 1.0f - std::clamp((road_mask ? (*road_mask)[i] : 0.0f) * 4.0f, 0.0f, 1.0f);
                        if (water_mask && (*water_mask)[i] > 0.05f && d > 0.0f) w = 0.0f;
                        if (w > weight[i] || (w > 0.0f && w == weight[i] && d < nearest[i])) {
                            weight[i] = w;
                            nearest[i] = d;
                            target[i] = pad.level;
                        }
                    });
                }
                for (std::size_t i = 0; i < n_cells; ++i) heights[i] += (target[i] - heights[i]) * weight[i];
                if (level_lots) {
                    // A neighbour on another level must not leave a step in front of a street door.
                    for (std::size_t k = 0; k < sites.size(); ++k) {
                        const Vec3f door = street_door_position(sites[k].b, grid_unit);
                        if (std::abs(grid.bilinear(heights, door.x, door.z) - pads[k].level) < 0.5f) continue;
                        grid.for_nodes(door.x - grid.cell_x, door.x + grid.cell_x, door.z - grid.cell_z, door.z + grid.cell_z, [&](std::size_t i, float, float) {
                            if (owner[i] == 0u || owner[i] == k + 1u) heights[i] = pads[k].level;
                        });
                    }
                }
            }

            // ---- Foundations: from the ground floor to below the lowest ground along the walls ----
            for (std::size_t k = 0; k < sites.size(); ++k) {
                BuildingSpec& b = sites[k].b;
                const auto& ring = pads[k].ring;
                float lowest = pads[k].level;
                for (std::size_t e = 0; e < ring.size(); ++e) {
                    const Vec3f a = ring[e], d = ring[(e + 1) % ring.size()] - ring[e];
                    const int steps = std::max(1, static_cast<int>(std::ceil(std::sqrt(d.x * d.x + d.z * d.z) / 1.5f)));
                    for (int q = 0; q < steps; ++q) {
                        const Vec3f p = a + d * (static_cast<float>(q) / static_cast<float>(steps));
                        lowest = std::min(lowest, grid.bilinear(heights, p.x, p.z));
                    }
                }
                b.foundation_depth_m = std::max(0.8f, b.center.y - lowest + 0.5f);
            }

            // ---- Interiors ----
            std::vector<BuildingSolveReport> reports(sites.size());
            parallel_for(0, sites.size(), 8, [&](std::size_t begin, std::size_t end) {
                for (std::size_t k = begin; k < end; ++k) {
                    BuildingSpec& b = sites[k].b;
                    reports[k] = solve_building(b, grid_unit, seed);
                    if (b.basement_floors > 0u) {
                        b.foundation_depth_m = std::max(b.foundation_depth_m, static_cast<float>(b.basement_floors) * b.floor_height_m + 0.4f);
                    }
                }
            });
            uint32_t walled_off = 0;
            for (const auto& r : reports) {
                city->window_partition_conflicts += r.window_conflicts;
                walled_off += r.dropped_rooms;
            }

            if (excavate) {
                const float margin = 0.25f;
                for (std::size_t k = 0; k < sites.size(); ++k) {
                    const BuildingSpec& b = sites[k].b;
                    if (b.basement_floors == 0u) continue;
                    const LocalRect inner = [&] {
                        LocalRect r{1e9f, -1e9f, 1e9f, -1e9f};
                        const auto& t = b.tiers.front();
                        if (!t.parts.empty()) return t.parts.front(); // The cellar lies under the street wing
                        for (const auto& p : t.outline) {
                            r.min_x = std::min(r.min_x, p.x); r.max_x = std::max(r.max_x, p.x);
                            r.min_z = std::min(r.min_z, p.z); r.max_z = std::max(r.max_z, p.z);
                        }
                        return r;
                    }();
                    const float floor_y = b.center.y - static_cast<float>(b.basement_floors) * b.floor_height_m - 0.5f;
                    const float c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad);
                    const Bounds2 r(pads[k].ring);
                    grid.for_nodes(r.min_x, r.max_x, r.min_z, r.max_z, [&](std::size_t i, float x, float z) {
                        const float dx = x - b.center.x, dz = z - b.center.z;
                        const float lx = dx * c + dz * s, lz = -dx * s + dz * c;
                        if (lx < inner.min_x + margin || lx > inner.max_x - margin || lz < inner.min_z + margin || lz > inner.max_z - margin) return;
                        // A node next to the facade would pull the ground down in front of the wall.
                        for (const float ox : {-grid.cell_x, 0.0f, grid.cell_x}) {
                            for (const float oz : {-grid.cell_z, 0.0f, grid.cell_z}) {
                                if (!point_in_poly_xz(x + ox, z + oz, pads[k].ring)) return;
                            }
                        }
                        heights[i] = std::min(heights[i], floor_y);
                    });
                }
            }

            // ---- Masks ----
            std::vector<uint8_t> near_building(n_cells, 0u);
            for (std::size_t k = 0; k < sites.size(); ++k) {
                const BuildingSpec& b = sites[k].b;
                const auto& ring = pads[k].ring;
                const bool core = b.zone == BuildingZone::Downtown || b.zone == BuildingZone::Historic;
                const bool works = b.zone == BuildingZone::Commercial || b.zone == BuildingZone::Industrial;
                const float urban_r = core ? 28.0f : works ? 20.0f : 10.0f, urban_v = core ? 0.95f : works ? 0.78f : 0.32f;
                const bool lot = b.shape == BuildingFootprintShape::Polygonal;
                const Bounds2 r(ring);
                const float pad = lot ? 2.5f : std::max(urban_r, 2.5f);
                grid.for_nodes(r.min_x - pad, r.max_x + pad, r.min_z - pad, r.max_z + pad, [&](std::size_t i, float x, float z) {
                    const bool inside = point_in_poly_xz(x, z, ring);
                    const float dx = x - b.center.x, dz = z - b.center.z, d = std::sqrt(dx * dx + dz * dz);
                    if (inside && lot) urban_mask[i] = std::max(urban_mask[i], 0.95f);
                    if (!lot && d < urban_r && (!water_mask || (*water_mask)[i] < 0.04f) && park_mask[i] < 0.35f) {
                        urban_mask[i] = std::max(urban_mask[i], smooth01(1.0f - d / urban_r) * urban_v);
                    }
                    if (bldg_mask[i] > 0.5f) return;
                    const float edge = inside ? 0.0f : distance_to_polygon_edge_xz(x, z, ring);
                    if (edge < (lot ? 0.01f : 0.75f)) bldg_mask[i] = 1.0f;
                    if (edge < 2.5f) near_building[i] = 1u;
                });
            }
            for (const auto& plan : blocks) { // Gardens in the open heart of the blocks
                const CityBlock& blk = plan.block;
                if (blk.is_park || blk.zone == BuildingZone::Industrial || blk.area_m2 < 2600.0f) continue;
                const float g = std::clamp(std::sqrt(blk.area_m2) * 0.22f, 9.0f, 20.0f);
                grid.for_nodes(blk.centroid.x - g, blk.centroid.x + g, blk.centroid.z - g, blk.centroid.z + g, [&](std::size_t i, float x, float z) {
                    const float dx = x - blk.centroid.x, dz = z - blk.centroid.z, d = std::sqrt(dx * dx + dz * dz);
                    if (d > g || near_building[i] || (road_mask && (*road_mask)[i] > 0.05f) || !point_in_poly_xz(x, z, blk.polygon)) return;
                    park_mask[i] = std::max(park_mask[i], std::clamp(1.0f - (d / g) * 0.65f, 0.35f, 1.0f) * 0.85f);
                    urban_mask[i] = std::min(urban_mask[i], 0.12f);
                });
            }
            std::vector<float> paved;
            if (!city->alleys.empty() || !city->parking_lots.empty()) paved = road_mask ? *road_mask : std::vector<float>(n_cells, 0.0f);
            auto pave = [&](const std::vector<Vec3f>& ring) {
                const Bounds2 r(ring);
                grid.for_nodes(r.min_x, r.max_x, r.min_z, r.max_z, [&](std::size_t i, float x, float z) {
                    if (!point_in_poly_xz(x, z, ring) || (water_mask && (*water_mask)[i] > 0.1f)) return;
                    paved[i] = std::max(paved[i], 0.95f);
                    park_mask[i] = 0.0f;
                    urban_mask[i] = std::max(urban_mask[i], 0.9f);
                });
            };
            for (auto& alley : city->alleys) {
                for (auto& p : alley.samples) p.y = grid.bilinear(heights, p.x, p.z);
                const Vec3f &a = alley.samples.front(), &b = alley.samples.back();
                const float dx = b.x - a.x, dz = b.z - a.z;
                // At least one node wide on a coarse terrain
                pave(oriented_rect((a + b) * 0.5f, std::atan2(dz, dx), std::sqrt(dx * dx + dz * dz), std::max(alley.width_m, grid.cell_x * 1.2f)));
            }
            for (const auto& p : city->parking_lots) pave(oriented_rect(p.center, p.yaw_rad, p.width_m, p.depth_m));

            for (const auto& s : sites) {
                if (!s.has_prop) continue;
                const char* kind = s.number % 3 == 0 ? "bench" : s.number % 3 == 1 ? "streetlamp" : "trash_bin";
                city->street_props.push_back({kind, {s.prop.x, grid.bilinear(heights, s.prop.x, s.prop.z), s.prop.z}, s.b.yaw_rad});
            }

            // ---- Piers, from the banks near the centre ----
            if (water_mask) {
                const uint32_t w = in_hf.width, h = in_hf.height;
                std::vector<Vec3f> anchors;
                for (uint32_t gy = 6; gy + 6 < h && anchors.size() < 4u; gy += 6) {
                    for (uint32_t gx = 6; gx + 6 < w && anchors.size() < 4u; gx += 6) {
                        const std::size_t i = static_cast<std::size_t>(gy) * w + gx;
                        if ((*water_mask)[i] > 0.08f) continue;
                        const float wx = static_cast<float>(gx) * grid.cell_x, wz = static_cast<float>(gy) * grid.cell_z;
                        const float cx = wx - city_center.x, cz = wz - city_center.z;
                        if (cx * cx + cz * cz > 420.0f * 420.0f || bldg_mask[i] > 0.5f) continue;
                        bool far_enough = true;
                        for (const auto& a : anchors) far_enough = far_enough && (wx - a.x) * (wx - a.x) + (wz - a.z) * (wz - a.z) >= 42.0f * 42.0f;
                        if (!far_enough) continue;
                        const int dirs[4][2] = {{4, 0}, {-4, 0}, {0, 4}, {0, -4}};
                        for (const auto& d : dirs) {
                            const std::size_t nx = static_cast<std::size_t>(static_cast<int>(gx) + d[0]), ny = static_cast<std::size_t>(static_cast<int>(gy) + d[1]);
                            if ((*water_mask)[ny * w + nx] <= 0.35f) continue;
                            WaterfrontPier pier;
                            const float y = heights[i] + 1.2f;
                            pier.start = {wx, y, wz};
                            pier.end = {wx + static_cast<float>(d[0]) * 5.5f, y, wz + static_cast<float>(d[1]) * 5.5f};
                            pier.width_m = 5.2f;
                            pier.has_lighthouse = anchors.empty();
                            city->waterfront_piers.push_back(pier);
                            anchors.push_back(pier.start);
                            break;
                        }
                    }
                }
            }

            city->blocks.reserve(blocks.size());
            for (auto& plan : blocks) city->blocks.push_back(std::move(plan.block));
            city->buildings.reserve(sites.size());
            for (auto& s : sites) city->buildings.push_back(std::move(s.b));

            auto hf = std::make_shared<Heightfield>(in_hf);
            hf->set_layer("height", std::move(heights));
            hf->set_layer("building_mask", std::move(bldg_mask));
            hf->set_layer("urban_mask", std::move(urban_mask));
            hf->set_layer("park_mask", std::move(park_mask));
            if (!paved.empty()) hf->set_layer("road_mask", std::move(paved));

            res.output = inputs[0];
            res.output.heightfield = std::move(hf);
            auto& meta = res.output.metadata;
            meta["city_districts"] = std::to_string(city->districts.size());
            meta["city_blocks"] = std::to_string(city->blocks.size());
            meta["city_parcels"] = std::to_string(city->parcels.size());
            meta["city_civic_landmarks"] = std::to_string(civic_count);
            meta["city_waterfront_piers"] = std::to_string(city->waterfront_piers.size());
            meta["city_building_sites"] = std::to_string(site_count);
            meta["city_max_buildings_requested"] = std::to_string(max_requested);
            meta["city_max_buildings_clamped"] = static_cast<int64_t>(max_bldgs) != max_requested ? "1" : "0";
            meta["city_lots_rejected_slope"] = std::to_string(rejected_slope);
            meta["city_walled_off_spaces"] = std::to_string(walled_off);
            meta["city_painted_blocks"] = std::to_string(painted_blocks);
            meta["city_alleys"] = std::to_string(city->alleys.size());
            meta["city_parking_lots"] = std::to_string(city->parking_lots.size());
            meta["city_retaining_walls"] = std::to_string(city->retaining_walls.size());
            res.output.city = std::move(city);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    register_city_mesh_operators(registry);
    register_nav_operators(registry);
    register_micro_detail_operators(registry);
}

} // namespace sx::ops
