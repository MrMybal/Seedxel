#include "test_support.hpp"

#include "sx/core/building_geometry.hpp"
#include "sx/core/parallel.hpp"
#include "sx/graph/graph.hpp"
#include "sx/mcp/session.hpp"
#include "sx/ops/city_ops.hpp"
#include "sx/ops/geo_ops.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace sx;
using sx::test::require;

namespace {

using Params = std::map<std::string, graph::ParamValue>;

const graph::OperatorRegistry& registry() {
    static const graph::OperatorRegistry reg = [] {
        graph::OperatorRegistry r;
        ops::register_city_operators(r);
        ops::register_geo_operators(r);
        return r;
    }();
    return reg;
}

graph::OpResult try_op(const std::string& type, const GeometryContainer& in, Params params = {}) {
    const auto* def = registry().find(type);
    require(def != nullptr, "missing operator " + type);
    graph::NodeInstance node;
    node.type = type;
    node.params = std::move(params);
    return def->execute(node, {in}, {});
}

GeometryContainer run_op(const std::string& type, const GeometryContainer& in, Params params = {}) {
    auto r = try_op(type, in, std::move(params));
    require(r.ok, type + ": " + r.error);
    return r.output;
}

// Street grid with one node every `block` metres, sheared by `skew`, on the ground y = height(x, z).
GeometryContainer make_world(const std::function<float(float, float)>& height, float skew = 0.0f, int nodes = 6, float block = 86.0f, float size = 560.0f) {
    auto hf = std::make_shared<Heightfield>();
    hf->width = hf->height = 281;
    hf->world_size_x = hf->world_size_z = size;
    auto net = std::make_shared<CurveNetwork>();
    const float start = (size - block * static_cast<float>(nodes - 1)) * 0.5f;
    for (int j = 0; j < nodes; ++j) {
        for (int i = 0; i < nodes; ++i) {
            CurveNode n;
            n.id = static_cast<uint32_t>(net->nodes.size());
            const float x = start + static_cast<float>(i) * block + skew * (static_cast<float>(j) - static_cast<float>(nodes - 1) * 0.5f);
            const float z = start + static_cast<float>(j) * block;
            n.position = {x, height(x, z), z};
            net->nodes.push_back(n);
        }
    }
    auto add_edge = [&](int a, int b) {
        CurveEdge e;
        e.id = static_cast<uint32_t>(net->edges.size());
        e.start_node = static_cast<uint32_t>(a);
        e.end_node = static_cast<uint32_t>(b);
        const Vec3f p = net->nodes[e.start_node].position, q = net->nodes[e.end_node].position;
        for (int k = 0; k <= 10; ++k) {
            Vec3f s = p + (q - p) * (static_cast<float>(k) / 10.0f);
            s.y = height(s.x, s.z);
            e.samples.push_back(s);
        }
        net->edges.push_back(std::move(e));
    };
    for (int j = 0; j < nodes; ++j) {
        for (int i = 0; i < nodes; ++i) {
            if (i + 1 < nodes) add_edge(j * nodes + i, j * nodes + i + 1);
            if (j + 1 < nodes) add_edge(j * nodes + i, (j + 1) * nodes + i);
        }
    }
    const std::size_t cells = static_cast<std::size_t>(hf->width) * hf->height;
    std::vector<float> h(cells), road(cells, 0.0f);
    for (uint32_t gz = 0; gz < hf->height; ++gz) {
        for (uint32_t gx = 0; gx < hf->width; ++gx) {
            const float x = static_cast<float>(gx) * hf->cell_size_x(), z = static_cast<float>(gz) * hf->cell_size_z();
            const std::size_t i = static_cast<std::size_t>(gz) * hf->width + gx;
            h[i] = height(x, z);
            for (const auto& e : net->edges) {
                const Vec3f a = e.samples.front(), b = e.samples.back();
                const float ex = b.x - a.x, ez = b.z - a.z;
                const float t = std::clamp(((x - a.x) * ex + (z - a.z) * ez) / (ex * ex + ez * ez), 0.0f, 1.0f);
                const float dx = x - a.x - ex * t, dz = z - a.z - ez * t;
                if (dx * dx + dz * dz < 25.0f) road[i] = 1.0f;
            }
        }
    }
    hf->set_layer("height", std::move(h));
    hf->set_layer("road_mask", std::move(road));
    GeometryContainer c;
    c.heightfield = std::move(hf);
    c.curves = std::move(net);
    return c;
}

float length(const Vec3f& v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }

float flat(float, float) { return 20.0f; }
float rolling(float x, float z) { return 40.0f + 9.0f * std::sin(x * 0.021f) + 7.0f * std::cos(z * 0.027f + x * 0.01f); }

GeometryContainer with_layer(const GeometryContainer& in, const char* name, const std::function<float(float, float)>& value) {
    auto hf = std::make_shared<Heightfield>(*in.heightfield);
    std::vector<float> data(static_cast<std::size_t>(hf->width) * hf->height);
    for (uint32_t gz = 0; gz < hf->height; ++gz) {
        for (uint32_t gx = 0; gx < hf->width; ++gx) {
            data[static_cast<std::size_t>(gz) * hf->width + gx] = value(static_cast<float>(gx) * hf->cell_size_x(), static_cast<float>(gz) * hf->cell_size_z());
        }
    }
    hf->set_layer(name, std::move(data));
    GeometryContainer out = in;
    out.heightfield = std::move(hf);
    return out;
}

float ground_at(const Heightfield& hf, float x, float z) {
    const auto col = hf.layer("height");
    const float u = x / hf.cell_size_x(), v = z / hf.cell_size_z();
    const std::size_t x0 = static_cast<std::size_t>(u), z0 = static_cast<std::size_t>(v), w = hf.width;
    const float fx = u - static_cast<float>(x0), fz = v - static_cast<float>(z0);
    const auto& d = *col;
    return (d[z0 * w + x0] * (1 - fx) + d[z0 * w + x0 + 1] * fx) * (1 - fz) + (d[(z0 + 1) * w + x0] * (1 - fx) + d[(z0 + 1) * w + x0 + 1] * fx) * fz;
}

// Every zone and shape, on a gentle and on a sheared street grid
const std::vector<GeometryContainer>& sample_cities() {
    static const std::vector<GeometryContainer> cities = [] {
        std::vector<GeometryContainer> v;
        v.push_back(run_op("city.generate_buildings", make_world(rolling), {{"max_buildings", int64_t{1000}}}));
        v.push_back(run_op("city.generate_buildings", make_world(flat, 34.0f), {{"max_buildings", int64_t{1000}}, {"seed", int64_t{7}}}));
        return v;
    }();
    return cities;
}

std::string label(const BuildingSpec& b) {
    return "building " + std::to_string(b.id) + " (shape " + std::to_string(static_cast<int>(b.shape)) + ", zone " + std::to_string(static_cast<int>(b.zone)) + ", civic " +
           std::to_string(static_cast<int>(b.civic_kind)) + ", " + std::to_string(b.floors) + " floors, " + std::to_string(b.width_m) + " x " + std::to_string(b.depth_m) + ")";
}

struct Solids {
    std::vector<StructuralElement> elements;
    std::map<std::pair<int, int>, std::vector<std::size_t>> cells; // 2 m columns
    explicit Solids(const BuildingSpec& b) : elements(build_structural_elements(b, true)) {
        for (std::size_t i = 0; i < elements.size(); ++i) {
            const auto& e = elements[i];
            const float c = std::abs(std::cos(e.yaw_rad)), s = std::abs(std::sin(e.yaw_rad));
            const float rx = e.half_extents.x * c + e.half_extents.z * s, rz = e.half_extents.x * s + e.half_extents.z * c;
            for (int x = cell(e.world_center.x - rx); x <= cell(e.world_center.x + rx); ++x) {
                for (int z = cell(e.world_center.z - rz); z <= cell(e.world_center.z + rz); ++z) cells[{x, z}].push_back(i);
            }
        }
    }
    static int cell(float v) { return static_cast<int>(std::floor(v * 0.5f)); }
    static bool contains(const StructuralElement& e, const Vec3f& p, float margin) {
        const float c = std::cos(e.yaw_rad), s = std::sin(e.yaw_rad);
        const float dx = p.x - e.world_center.x, dz = p.z - e.world_center.z;
        const Vec3f l{dx * c + dz * s, p.y - e.world_center.y, -dx * s + dz * c};
        if (std::abs(l.x) > e.half_extents.x - margin || std::abs(l.y) > e.half_extents.y - margin || std::abs(l.z) > e.half_extents.z - margin) return false;
        for (const auto& pl : e.clip_planes) {
            if (pl.normal.x * l.x + pl.normal.y * l.y + pl.normal.z * l.z > pl.distance - margin) return false;
        }
        return true;
    }
    template <typename Fn> void at(const Vec3f& p, float margin, Fn&& fn) const {
        const auto it = cells.find({cell(p.x), cell(p.z)});
        if (it == cells.end()) return;
        for (const std::size_t i : it->second) {
            if (contains(elements[i], p, margin)) fn(elements[i]);
        }
    }
};

const RoomSpec* find_room(const BuildingSpec& b, uint32_t id) {
    for (const auto& fp : b.floorplans) {
        for (const auto& r : fp.rooms) {
            if (r.id == id) return &r;
        }
    }
    return nullptr;
}

float level_of(const BuildingSpec& b, uint32_t floor_index) {
    for (const auto& fp : b.floorplans) {
        if (fp.floor_index == floor_index) return fp.elevation_y;
    }
    throw std::runtime_error("no floor plan " + std::to_string(floor_index));
}

// Rooms reached from the street through doorways, stairs and lifts.
std::set<uint32_t> walkable_rooms(const BuildingSpec& b) {
    std::map<uint32_t, std::vector<uint32_t>> adj;
    std::vector<uint32_t> todo;
    for (const auto& d : b.interior_doors) {
        if (d.is_exterior) {
            const Vec3f p = b.local_to_world(d.local_pos);
            if (std::hypot(p.x - b.entrance_world_pos.x, p.z - b.entrance_world_pos.z) < 1.0f) todo.push_back(d.room_a);
            continue;
        }
        adj[d.room_a].push_back(d.room_b);
        adj[d.room_b].push_back(d.room_a);
    }
    for (const auto& core : b.vertical_cores) {
        const float y = level_of(b, core.from_floor);
        const RoomType type = core.is_elevator ? RoomType::Elevator : RoomType::Stairwell;
        const RoomSpec *low = nullptr, *high = nullptr;
        for (const auto& fp : b.floorplans) {
            for (const auto& r : fp.rooms) {
                if (std::abs(fp.elevation_y - y) < 0.1f && r.type == type) low = &r;
                if (std::abs(fp.elevation_y - y - b.floor_height_m) < 0.1f && (r.type == type || (!core.is_elevator && r.type == RoomType::Attic))) high = &r;
            }
        }
        require(low && high, label(b) + ": a core joins no rooms");
        adj[low->id].push_back(high->id);
        adj[high->id].push_back(low->id);
    }
    std::set<uint32_t> seen(todo.begin(), todo.end());
    while (!todo.empty()) {
        const uint32_t u = todo.back();
        todo.pop_back();
        for (const uint32_t v : adj[u]) {
            if (seen.insert(v).second) todo.push_back(v);
        }
    }
    return seen;
}

void rooms_are_reachable() {
    std::size_t rooms = 0, doors = 0;
    for (const auto& city : sample_cities()) {
        for (const auto& b : city.city->buildings) {
            const auto seen = walkable_rooms(b);
            std::size_t n = 0;
            for (const auto& fp : b.floorplans) n += fp.rooms.size();
            for (const auto& fp : b.floorplans) {
                for (const auto& r : fp.rooms) {
                    require(seen.count(r.id) == 1, label(b) + ": room " + std::to_string(r.id) + " type " + std::to_string(static_cast<int>(r.type)) + " floor " +
                                                       std::to_string(fp.floor_index) + " cannot be reached");
                }
            }
            rooms += n;
            doors += b.interior_doors.size();
        }
    }
    require(rooms > 2000 && doors > 2000, "too few rooms or doors: " + std::to_string(rooms) + ", " + std::to_string(doors));
}

// A 1.7 m person walks from every door to the middle of its rooms, and up every stair, without touching a solid.
void walks_are_clear() {
    std::size_t steps = 0, blocked = 0;
    std::string first;
    for (const auto& city : sample_cities()) {
        for (std::size_t k = 0; k < city.city->buildings.size(); k += 2) {
            const BuildingSpec& b = city.city->buildings[k];
            const Solids solids(b);
            auto walk = [&](const Vec3f& a, const Vec3f& c, bool on_steps, const std::string& what) {
                const float len = std::hypot(c.x - a.x, c.z - a.z);
                const int n = std::max(1, static_cast<int>(len / 0.15f));
                for (int i = 0; i <= n; ++i) {
                    const Vec3f p = a + (c - a) * (static_cast<float>(i) / static_cast<float>(n));
                    for (const float up : {0.35f, 1.0f, 1.7f}) {
                        ++steps;
                        solids.at(b.local_to_world({p.x, p.y + up, p.z}), 0.01f, [&](const StructuralElement& e) {
                            ++blocked;
                            if (first.empty()) first = label(b) + ": " + what + " hits kind " + std::to_string(static_cast<int>(e.kind)) + " at local " + std::to_string(p.x) + ", " +
                                                       std::to_string(p.y + up) + ", " + std::to_string(p.z);
                        });
                    }
                    bool supported = false;
                    for (const float down : {0.03f, 0.12f, 0.2f}) {
                        solids.at(b.local_to_world({p.x, p.y - down, p.z}), -0.005f, [&](const StructuralElement&) { supported = true; });
                    }
                    if (!supported && !on_steps) {
                        ++blocked;
                        if (first.empty()) first = label(b) + ": " + what + " has no floor at local " + std::to_string(p.x) + ", " + std::to_string(p.y) + ", " + std::to_string(p.z);
                    }
                }
            };
            for (const auto& d : b.interior_doors) {
                for (const uint32_t id : {d.room_a, d.room_b}) {
                    const RoomSpec* r = find_room(b, id);
                    require(r != nullptr, label(b) + ": door of an unknown room");
                    Vec3f to = r->nav_point;
                    to.y = d.local_pos.y;
                    if (r->type == RoomType::Elevator) continue;
                    Vec3f in = d.local_pos;
                    float& across = d.along_x ? in.z : in.x;
                    const float target = d.along_x ? to.z : to.x;
                    across += std::clamp(target - across, -0.55f, 0.55f);
                    walk(d.local_pos, in, false, "threshold of room type " + std::to_string(static_cast<int>(r->type)));
                    walk(in, to, false, "door of room type " + std::to_string(static_cast<int>(r->type)));
                }
            }
            for (const auto& core : b.vertical_cores) {
                if (core.is_elevator) continue;
                const float y0 = level_of(b, core.from_floor) - b.center.y, half = b.floor_height_m * 0.5f;
                const RoomSpec* well = nullptr;
                for (const auto& fp : b.floorplans) {
                    for (const auto& r : fp.rooms) {
                        if (fp.floor_index == core.from_floor && r.type == RoomType::Stairwell) well = &r;
                    }
                }
                require(well != nullptr && core.step_count >= 12, label(b) + ": stairs without a stairwell or without steps");
                float run = 0.0f;
                for (const auto& pl : b.placements) {
                    if (pl.floor_index == core.from_floor && pl.piece_id == "stair_flight") run = pl.scale.z;
                }
                const bool foot_max = well->nav_point.z > (core.min_z + core.max_z) * 0.5f;
                const float foot = foot_max ? core.max_z : core.min_z, turn = foot_max ? foot - run : foot + run;
                const float xa = core.min_x + (core.max_x - core.min_x) * 0.25f, xb = core.min_x + (core.max_x - core.min_x) * 0.75f;
                // The first and last run follow the steps; its slope is checked a hand above them.
                const Vec3f path[4] = {{xa, y0 + 0.1f, foot}, {xa, y0 + half + 0.1f, turn}, {xb, y0 + half + 0.1f, turn}, {xb, y0 + 2.0f * half + 0.1f, foot}};
                Vec3f start = well->nav_point;
                start.y = y0;
                walk(start, {xa, y0, foot}, false, "stair foot");
                for (int i = 0; i < 3; ++i) walk(path[i], path[i + 1], true, "stair");
            }
        }
    }
    require(steps > 50000, "too few samples");
    require(blocked == 0, std::to_string(blocked) + " of " + std::to_string(steps) + " samples blocked, first: " + first);
}

void walls_and_slabs_match_the_plan() {
    for (const auto& city : sample_cities()) {
        for (std::size_t k = 0; k < city.city->buildings.size(); k += 3) {
            const BuildingSpec& b = city.city->buildings[k];
            const Solids solids(b);
            auto slab_at = [&](float x, float z, float world_y) {
                bool hit = false;
                const Vec3f p = b.local_to_world({x, 0.0f, z});
                for (const float d : {0.03f, 0.12f, 0.2f}) {
                    solids.at({p.x, world_y - d, p.z}, -0.005f, [&](const StructuralElement& e) { hit = hit || e.kind == StructuralKind::FloorSlab || e.kind == StructuralKind::RoofSlab; });
                }
                return hit;
            };
            for (const auto& core : b.vertical_cores) {
                const float above = level_of(b, core.from_floor) + b.floor_height_m;
                for (const float u : {0.25f, 0.75f}) {
                    for (const float v : {0.3f, 0.5f, 0.7f}) {
                        require(!slab_at(core.min_x + (core.max_x - core.min_x) * u, core.min_z + (core.max_z - core.min_z) * v, above), label(b) + ": a slab closes a stairwell or a lift shaft");
                    }
                }
            }
            for (const auto& fp : b.floorplans) {
                for (const auto& r : fp.rooms) {
                    if (r.type == RoomType::Stairwell || r.type == RoomType::Elevator) continue;
                    require(slab_at(r.nav_point.x, r.nav_point.z, fp.elevation_y), label(b) + ": a room without a floor");
                }
            }
        }
    }
}

void foundations_reach_the_ground() {
    std::size_t deep = 0;
    for (const char* mode : {"levelled", "raw"}) {
        const auto world = make_world(rolling);
        const auto city = run_op("city.generate_buildings", world, {{"max_buildings", int64_t{1000}}, {"level_lots", std::string(mode) == "levelled"}, {"max_slope_deg", 20.0}});
        for (const auto& b : city.city->buildings) {
            const auto outline = building_tiers(b).front().outline;
            float lowest = b.center.y;
            for (const auto& e : build_structural_elements(b)) {
                if (e.kind == StructuralKind::ExteriorWall) lowest = std::min(lowest, e.world_center.y - e.half_extents.y);
            }
            for (std::size_t i = 0; i < outline.size(); ++i) {
                for (int s = 0; s < 4; ++s) {
                    const Vec3f p = b.local_to_world(outline[i] + (outline[(i + 1) % outline.size()] - outline[i]) * (static_cast<float>(s) * 0.25f));
                    require(lowest <= ground_at(*city.heightfield, p.x, p.z) + 0.01f, label(b) + " floats above the ground (" + mode + "): " + std::to_string(lowest) + " over " + std::to_string(ground_at(*city.heightfield, p.x, p.z)));
                }
            }
            if (b.foundation_depth_m > 2.5f) ++deep;
        }
    }
    require(deep > 0, "every foundation has the same depth on a hilly ground");
}

void steep_lots_stay_empty() {
    // Flat west, 35 degree slope in the east
    const auto world = make_world([](float x, float) { return x < 280.0f ? 20.0f : 20.0f + (x - 280.0f) * 0.7f; });
    Params p{{"max_buildings", int64_t{1000}}, {"max_slope_deg", 25.0}, {"terrace_blocks", false}};
    const auto city = run_op("city.generate_buildings", world, p);
    std::size_t west = 0, east = 0;
    for (const auto& b : city.city->buildings) (b.center.x < 270.0f ? west : b.center.x > 295.0f ? east : west)++;
    require(west > 40 && east == 0, "buildings on a 35 degree slope: " + std::to_string(east));
    require(std::stoi(city.metadata.at("city_lots_rejected_slope")) > 0, "rejected lots are not reported");
    p["max_slope_deg"] = 60.0;
    const auto all = run_op("city.generate_buildings", world, p);
    east = 0;
    for (const auto& b : all.city->buildings) east += b.center.x > 295.0f ? 1u : 0u;
    require(east > 20, "max_slope_deg = 60 still leaves the slope empty");
}

void retaining_walls_hold_the_platforms() {
    const auto& hills = sample_cities()[0];
    require(!hills.city->retaining_walls.empty(), "no retaining wall on a hilly ground");
    for (const auto& w : hills.city->retaining_walls) {
        require(w.bottom_y < std::min(w.start.y, w.end.y), "a retaining wall upside down");
        const float mx = (w.start.x + w.end.x) * 0.5f, mz = (w.start.z + w.end.z) * 0.5f;
        require(w.bottom_y <= ground_at(*hills.heightfield, mx, mz) + 0.05f, "a retaining wall that does not reach the ground");
    }
    require(sample_cities()[1].city->retaining_walls.empty(), "retaining walls on a flat ground");
}

void rooms_stay_inside_the_outline() {
    std::size_t polygonal = 0, wings = 0;
    for (const auto& city : sample_cities()) {
        for (const auto& b : city.city->buildings) {
            const auto tiers = building_tiers(b);
            polygonal += b.shape == BuildingFootprintShape::Polygonal ? 1u : 0u;
            wings += b.shape == BuildingFootprintShape::LShape || b.shape == BuildingFootprintShape::UShapeCourtyard ? 1u : 0u;
            for (const auto& fp : b.floorplans) {
                const BuildingTier* tier = &tiers.front();
                for (const auto& t : tiers) {
                    if (fp.floor_index >= t.first_floor && fp.floor_index < t.first_floor + t.floor_count) tier = &t;
                }
                if (fp.floor_index == b.floors && b.has_attic) tier = &tiers.back();
                const auto grown = offset_polygon_xz(tier->outline, -0.02f);
                for (const auto& r : fp.rooms) {
                    require(point_in_poly_xz(r.nav_point.x, r.nav_point.z, grown), label(b) + ": a room outside the walls");
                    std::vector<Vec3f> corners = r.polygon; // Cut rooms only, the others are their rectangle
                    if (corners.empty()) {
                        for (const auto& [x, z] : {std::pair{r.min_x, r.min_z}, std::pair{r.max_x, r.min_z}, std::pair{r.max_x, r.max_z}, std::pair{r.min_x, r.max_z}}) corners.push_back(b.local_to_world({x, 0.0f, z}));
                    }
                    for (const auto& w : corners) {
                        const float dx = w.x - b.center.x, dz = w.z - b.center.z, c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad);
                        require(point_in_poly_xz(dx * c + dz * s, -dx * s + dz * c, grown), label(b) + ": a room corner outside the walls");
                    }
                }
            }
            if (b.id % 4u == 0u) {
                const auto grown = offset_polygon_xz(tiers.front().outline, -0.03f);
                for (const auto& e : build_structural_elements(b)) {
                    if (e.kind != StructuralKind::Partition && !(e.kind == StructuralKind::FloorSlab && e.load_bearing)) continue;
                    if (e.world_center.y > b.center.y + b.floor_height_m) continue;
                    for (const auto& w : structural_element_vertices(e)) {
                        const float dx = w.x - b.center.x, dz = w.z - b.center.z, c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad);
                        require(point_in_poly_xz(dx * c + dz * s, -dx * s + dz * c, grown), label(b) + ": a partition or slab crosses the facade");
                    }
                }
            }
        }
    }
    require(polygonal > 40 && wings > 20, "too few polygonal or winged buildings: " + std::to_string(polygonal) + ", " + std::to_string(wings));
}

void painted_zones_are_honoured() {
    const auto world = make_world(flat);
    auto painted = with_layer(world, "zone_paint", [](float x, float) { return x < 280.0f ? 4.0f : 0.0f; }); // Industrial in the west
    const auto city = run_op("city.generate_buildings", painted, {{"max_buildings", int64_t{1000}}});
    std::size_t west = 0;
    std::set<BuildingZone> east;
    for (const auto& b : city.city->buildings) {
        if (b.center.x < 200.0f && b.civic_kind == CivicLandmarkKind::None) {
            require(b.zone == BuildingZone::Industrial, label(b) + ": not of the painted zone");
            ++west;
        } else if (b.center.x > 370.0f) {
            east.insert(b.zone);
        }
    }
    require(west > 20 && east.size() > 1, "unpainted ground lost its districts");
    require(std::stoi(city.metadata.at("city_painted_blocks")) > 0, "painted blocks are not reported");

    auto floors_at = [&](float density) {
        auto in = with_layer(with_layer(world, "zone_paint", [](float, float) { return 1.0f; }), "density_paint", [=](float, float) { return density; });
        const auto c = run_op("city.generate_buildings", in, {{"max_buildings", int64_t{1000}}});
        double sum = 0.0;
        for (const auto& b : c.city->buildings) sum += b.floors;
        return sum / static_cast<double>(c.city->buildings.size());
    };
    const double low = floors_at(0.2f), high = floors_at(1.0f);
    require(high > low * 1.5, "painted density has no effect on the height: " + std::to_string(low) + " vs " + std::to_string(high));

    require(!try_op("city.generate_buildings", with_layer(world, "zone_paint", [](float, float) { return 9.0f; })).ok, "an unknown painted zone is accepted");
    require(!try_op("city.generate_buildings", with_layer(world, "density_paint", [](float, float) { return 3.0f; })).ok, "a painted density of 3 is accepted");
}

void max_buildings_is_spread_and_reported() {
    const auto world = make_world(flat);
    const auto all = run_op("city.generate_buildings", world, {{"max_buildings", int64_t{20000}}});
    const auto some = run_op("city.generate_buildings", world, {{"max_buildings", int64_t{60}}});
    require(some.city->buildings.size() == 60, "max_buildings = 60 gives " + std::to_string(some.city->buildings.size()));
    std::set<uint32_t> blocks_all, blocks_some;
    std::size_t quarter[4] = {};
    for (const auto& b : all.city->buildings) blocks_all.insert(b.block_id);
    for (const auto& b : some.city->buildings) {
        blocks_some.insert(b.block_id);
        ++quarter[(b.center.x > 280.0f ? 1 : 0) + (b.center.z > 280.0f ? 2 : 0)];
    }
    for (const std::size_t q : quarter) require(q >= 8, "a quarter of the city holds only " + std::to_string(q) + " of 60 buildings");
    require(blocks_some.size() * 10 >= blocks_all.size() * 9, "blocks left empty: " + std::to_string(blocks_all.size() - blocks_some.size()));
    require(some.metadata.at("city_max_buildings_clamped") == "0" && all.metadata.at("city_max_buildings_clamped") == "0", "a value in range is reported as clamped");
    const auto over = run_op("city.generate_buildings", world, {{"max_buildings", int64_t{1000000}}});
    require(over.metadata.at("city_max_buildings_clamped") == "1" && over.metadata.at("city_max_buildings_requested") == "1000000", "the clamp is not reported");
}

std::shared_ptr<const PolyMesh> box_mesh(const Vec3f& size, const Vec3f& origin) {
    SolidMesh m;
    StructuralElement e;
    e.half_extents = size * 0.5f;
    e.world_center = origin;
    append_structural_element(m, e, {1.0f, 1.0f, 1.0f});
    auto mesh = std::make_shared<PolyMesh>();
    mesh->positions = std::make_shared<std::vector<Vec3f>>(m.positions);
    mesh->normals = std::make_shared<std::vector<Vec3f>>(m.normals);
    mesh->indices = std::make_shared<std::vector<uint32_t>>(m.indices);
    return mesh;
}

void kit_roles_and_scales() {
    auto in = sample_cities()[0];
    auto kit = std::make_shared<ModularKit>();
    kit->name = "test";
    auto add = [&](const char* id, std::vector<std::string> tags, const Vec3f& size) {
        ModularPieceDef d;
        d.id = id;
        d.tags = std::move(tags);
        d.loaded_mesh = box_mesh(size, {5.0f, 2.0f, -3.0f}); // Off-centre pivot
        kit->pieces.push_back(std::move(d));
    };
    add("SM_Blank", {"wall"}, {2.0f, 3.0f, 0.2f});
    add("SM_Win", {"window"}, {4.0f, 3.0f, 0.5f});
    add("SM_Entrance", {"door"}, {4.0f, 3.0f, 0.5f});
    add("SM_Floor", {"slab"}, {4.0f, 0.2f, 4.0f});
    add("SM_Top", {"roof"}, {4.0f, 1.0f, 4.0f});
    in.modular_kit = kit;
    const auto out = run_op("city.assemble_modular_kit", in, {{"max_buildings", int64_t{0}}});
    const auto& set = *out.instances;
    require(set.prototypes.size() == 5 && set.scales3.size() == set.count(), "prototypes or non-uniform scales are missing");
    std::map<uint32_t, const InstancePrototype*> by_id;
    std::map<std::string, std::size_t> uses;
    for (const auto& p : set.prototypes) {
        require(p.mesh != nullptr, "a kit prototype without its mesh");
        const auto box = p.mesh->compute_bounds();
        require(std::abs(box.min_pt.y) < 1e-4f && std::abs(box.min_pt.x + box.max_pt.x) < 1e-3f, "a prototype whose base is not at the origin");
        by_id[p.id] = &p;
    }
    for (const uint32_t id : set.prototype_ids) ++uses[by_id.at(id)->name];
    for (const char* name : {"SM_Blank", "SM_Win", "SM_Entrance", "SM_Floor", "SM_Top"}) require(uses[name] > 0, std::string(name) + " is never used");

    // Every instance fills exactly the module it stands for.
    std::size_t at = 0, windows = 0;
    for (const auto& b : in.city->buildings) {
        const bool outline = b.tiers.front().parts.empty();
        for (const auto& pl : b.placements) {
            if (pl.is_interior || (outline && pl.piece_id == "floor_slab")) continue;
            if (at >= set.count() || length(set.positions[at] - pl.world_pos) > 1e-3f) continue; // Module without a piece
            const auto box = by_id.at(set.prototype_ids[at])->mesh->compute_bounds();
            const Vec3f s = set.scale3_at(at);
            require(std::abs((box.max_pt.x - box.min_pt.x) * s.x - std::max(0.02f, pl.scale.x)) < 0.01f && std::abs((box.max_pt.y - box.min_pt.y) * s.y - std::max(0.02f, pl.scale.y)) < 0.01f,
                    label(b) + ": a " + pl.piece_id + " does not fill its module");
            if (pl.piece_id == "wall_window") {
                require(by_id.at(set.prototype_ids[at])->name == "SM_Win", "a window bay without the window piece");
                ++windows;
            }
            ++at;
        }
    }
    require(at == set.count() && windows > 1000, "instances do not follow the modules: " + std::to_string(at) + " of " + std::to_string(set.count()));
}

void grammar_changes_the_mesh() {
    const auto& in = sample_cities()[0];
    const char* rules = R"({"Historic":{"ground":"arcade","mid":"none","attic":"none","corner":"turret","material":"wood"},"Commercial":{"attic":"mansard_dormers"}})";
    const auto out = run_op("city.apply_cga_grammar", in, {{"cga_rules_json", std::string(rules)}});
    require(std::stoi(out.metadata.at("cga_styled_buildings")) > 50, "too few buildings restyled");
    std::size_t historic = 0, turrets = 0, changed = 0;
    for (std::size_t i = 0; i < in.city->buildings.size(); ++i) {
        const auto &a = in.city->buildings[i], &b = out.city->buildings[i];
        const auto ea = build_structural_elements(a), eb = build_structural_elements(b);
        bool same = ea.size() == eb.size();
        for (std::size_t k = 0; same && k < ea.size(); ++k) {
            same = length(ea[k].world_center - eb[k].world_center) < 1e-5f && length(ea[k].half_extents - eb[k].half_extents) < 1e-5f && ea[k].material == eb[k].material;
        }
        if (b.civic_kind != CivicLandmarkKind::None || (b.zone != BuildingZone::Historic && b.zone != BuildingZone::Commercial)) {
            require(same, label(b) + ": a building without rule was modified");
            continue;
        }
        changed += same ? 0u : 1u;
        if (b.zone != BuildingZone::Historic) continue;
        ++historic;
        require(!b.has_balconies && !b.has_dormers && b.has_ground_arcades && b.facade_material == "wood", label(b) + ": rules not applied");
        turrets += b.has_corner_turret ? 1u : 0u;
        bool wood = false;
        for (const auto& e : eb) {
            wood = wood || (e.kind == StructuralKind::ExteriorWall && e.material == "wood");
        }
        require(wood, label(b) + ": the material does not reach the walls");
        for (const auto& pl : b.placements) require(pl.piece_id != "balcony_slab" && pl.piece_id != "roof_dormer", label(b) + ": a balcony or dormer is left");
    }
    require(historic > 20 && turrets > 0 && changed > 50, "the grammar has too little effect");
    const auto ma = run_op("city.to_mesh", in), mb = run_op("city.to_mesh", out);
    require(ma.mesh->triangle_count() != mb.mesh->triangle_count(), "city.to_mesh ignores the grammar");
    for (const char* bad : {R"({"Oldtown":{"ground":"arcade"}})", R"({"Historic":{"floor":"arcade"}})", R"({"Historic":{"ground":"arcades"}})", "[1"}) {
        require(!try_op("city.apply_cga_grammar", in, {{"cga_rules_json", std::string(bad)}}).ok, std::string("accepted: ") + bad);
    }
}

void large_blocks_are_cut_by_alleys() {
    const auto world = make_world(flat, 0.0f, 2, 330.0f); // One block of 330 m
    const auto city = run_op("city.generate_buildings", world, {{"max_buildings", int64_t{1000}}, {"max_block_area_m2", 24000.0}});
    require(city.city->blocks.size() >= 5 && city.city->alleys.size() >= 4, "blocks " + std::to_string(city.city->blocks.size()) + ", alleys " + std::to_string(city.city->alleys.size()));
    double area = 0.0;
    for (const auto& b : city.city->blocks) {
        require(b.area_m2 <= 24001.0f, "a block of " + std::to_string(b.area_m2) + " m2 is left");
        area += b.area_m2;
    }
    require(std::abs(area - 330.0 * 330.0) < 330.0 * 330.0 * 0.01, "the cut loses ground");
    std::size_t inside = 0;
    for (const auto& b : city.city->buildings) {
        inside += b.center.x > 180.0f && b.center.x < 380.0f && b.center.z > 180.0f && b.center.z < 380.0f ? 1u : 0u;
        for (const auto& alley : city.city->alleys) {
            for (const auto& p : alley.samples) {
                float x0, x1, z0, z1;
                b.local_footprint_bounds(x0, x1, z0, z1);
                const float dx = p.x - b.center.x, dz = p.z - b.center.z, c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad);
                const float lx = dx * c + dz * s, lz = -dx * s + dz * c;
                require(lx < x0 || lx > x1 || lz < z0 || lz > z1, label(b) + " stands on an alley");
            }
        }
    }
    require(inside > 10, "the heart of the large block is empty");
    const auto nav = run_op("nav.build_city_graph", city);
    require(nav.navigation->reachable_entrances == nav.navigation->total_entrances, "buildings along the alleys cannot be reached");
}

// Separating axis test on the convex parts of two outlines
bool outlines_overlap(const BuildingSpec& a, const BuildingSpec& b, float tolerance) {
    auto world_parts = [](const BuildingSpec& s) {
        auto parts = convex_parts_xz(building_tiers(s).front().outline);
        for (auto& p : parts) {
            for (auto& v : p) v = s.local_to_world(v);
        }
        return parts;
    };
    const auto pa = world_parts(a), pb = world_parts(b);
    for (const auto& u : pa) {
        for (const auto& v : pb) {
            bool apart = false;
            for (const auto* edges : {&u, &v}) {
                for (std::size_t i = 0; i < edges->size() && !apart; ++i) {
                    const Vec3f e = (*edges)[(i + 1) % edges->size()] - (*edges)[i];
                    const float len = std::hypot(e.x, e.z);
                    if (len < 1e-4f) continue;
                    float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
                    for (int k = 0; k < 2; ++k) {
                        for (const auto& p : k == 0 ? u : v) {
                            const float d = (p.x * e.z - p.z * e.x) / len;
                            lo[k] = std::min(lo[k], d);
                            hi[k] = std::max(hi[k], d);
                        }
                    }
                    apart = hi[0] < lo[1] + tolerance || hi[1] < lo[0] + tolerance;
                }
            }
            if (!apart) return true;
        }
    }
    return false;
}

void footprints_never_overlap() {
    std::size_t civic = 0;
    for (int seed = 0; seed < 4; ++seed) {
        const auto city = run_op("city.generate_buildings", make_world(flat, static_cast<float>(seed) * 12.0f), {{"max_buildings", int64_t{1000}}, {"seed", int64_t{seed * 77}}});
        const auto& all = city.city->buildings;
        for (std::size_t i = 0; i < all.size(); ++i) {
            civic += all[i].civic_kind != CivicLandmarkKind::None ? 1u : 0u;
            for (std::size_t j = i + 1; j < all.size(); ++j) {
                if (std::hypot(all[i].center.x - all[j].center.x, all[i].center.z - all[j].center.z) > 60.0f) continue;
                require(!outlines_overlap(all[i], all[j], 0.03f), label(all[i]) + " overlaps " + label(all[j]));
            }
            for (const auto& lot : city.city->parking_lots) {
                BuildingSpec pad;
                pad.center = lot.center;
                pad.yaw_rad = lot.yaw_rad;
                pad.width_m = lot.width_m;
                pad.depth_m = lot.depth_m;
                require(!outlines_overlap(all[i], pad, 0.03f), label(all[i]) + " stands on a car park");
            }
        }
    }
    require(civic >= 12, "too few civic buildings: " + std::to_string(civic));
}

void destroyed_buildings_are_skipped() {
    auto gone = sample_cities()[0];
    auto layout = std::make_shared<CityLayout>(*gone.city);
    for (auto& b : layout->buildings) b.is_destroyed = b.id != layout->buildings.front().id;
    layout->parking_lots.clear();
    layout->alleys.clear();
    layout->retaining_walls.clear();
    const BuildingSpec& kept = layout->buildings.front();
    gone.city = layout;
    auto check_near = [&](const Vec3f& p, const char* what) {
        require(std::hypot(p.x - kept.center.x, p.z - kept.center.z) < 40.0f, std::string(what) + " of a destroyed building");
    };
    const auto mesh = run_op("city.to_mesh", gone);
    require(mesh.mesh->triangle_count() > 100, "the standing building is missing");
    for (const auto& p : *mesh.mesh->positions) check_near(p, "mesh");

    auto kit = std::make_shared<ModularKit>();
    ModularPieceDef wall;
    wall.id = "wall";
    wall.loaded_mesh = box_mesh({4.0f, 3.0f, 0.3f}, {});
    kit->pieces.push_back(wall);
    auto with_kit = gone;
    with_kit.modular_kit = kit;
    const auto dressed = run_op("city.assemble_modular_kit", with_kit, {{"max_buildings", int64_t{4}}});
    require(dressed.instances->count() > 0 && dressed.metadata.at("modular_kit_buildings") == "1", "the kit does not skip destroyed buildings");
    for (const auto& p : dressed.instances->positions) check_near(p, "kit piece");

    const auto nav = run_op("nav.build_city_graph", gone);
    require(nav.navigation->total_entrances == 1, "entrances of destroyed buildings");
    for (const auto& w : nav.navigation->waypoints) require(w.building_id == 0 || w.building_id == kept.id, "waypoint of a destroyed building");

    // Ruined ground is ordinary ground again for the micro details: the standing city keeps its floors clear.
    const auto details = run_op("details.micro_scatter_cm", gone);
    const auto before = run_op("details.micro_scatter_cm", sample_cities()[0]);
    require(details.micro_details && before.micro_details, "no micro details");
    auto inside = [&](const GeometryContainer& g) {
        std::size_t n = 0;
        for (const auto& p : g.micro_details->positions) {
            for (const auto& b : layout->buildings) {
                if (std::hypot(p.x - b.center.x, p.z - b.center.z) > 30.0f) continue;
                std::vector<Vec3f> ring = building_tiers(b).front().outline;
                for (auto& v : ring) v = b.local_to_world(v);
                n += b.is_destroyed && point_in_poly_xz(p.x, p.z, offset_polygon_xz(ring, 2.5f)) ? 1u : 0u;
            }
        }
        return n;
    };
    const std::size_t ruined = inside(details), standing = inside(before);
    require(standing == 0 && ruined > 0, "micro details inside footprints: " + std::to_string(standing) + " standing, " + std::to_string(ruined) + " ruined");
}

void entrances_use_the_nearest_sidewalk() {
    const auto nav = run_op("nav.build_city_graph", sample_cities()[1]);
    const auto& g = *nav.navigation;
    require(g.reachable_entrances == g.total_entrances && g.reachable_rooms == g.total_rooms && g.total_rooms > 5000, "part of the city cannot be reached");
    std::map<uint32_t, float> linked;
    auto street = [&](const NavWaypoint& w) { return w.building_id == 0 && !w.is_interior && !w.is_building_entrance && w.agent_mask == NavAgent_Pedestrian; };
    for (const auto& l : g.links) {
        const NavWaypoint *a = &g.waypoints[l.from_id], *b = &g.waypoints[l.to_id];
        if (b->is_building_entrance) std::swap(a, b);
        if (a->is_building_entrance && street(*b)) linked[a->id] = length(b->position - a->position);
    }
    require(linked.size() == g.total_entrances, "entrances without a sidewalk");
    for (const auto& [id, d] : linked) {
        float best = 1e9f;
        for (const auto& w : g.waypoints) {
            if (street(w)) best = std::min(best, length(w.position - g.waypoints[id].position));
        }
        require(d <= best + 1e-3f, "entrance linked " + std::to_string(d) + " m away, a sidewalk is at " + std::to_string(best));
    }
}

void the_city_grows_with_the_year() {
    const auto world = make_world(rolling);
    std::map<uint32_t, const BuildingSpec*> previous;
    std::vector<GeometryContainer> keep;
    for (const int64_t year : {1850, 1900, 1950, 1990, 0}) {
        keep.push_back(run_op("city.generate_buildings", world, {{"max_buildings", int64_t{1000}}, {"year", year}}));
        std::map<uint32_t, const BuildingSpec*> now;
        for (const auto& b : keep.back().city->buildings) {
            require(year == 0 || b.construction_year <= year, label(b) + " is built after " + std::to_string(year));
            now[b.id] = &b;
        }
        for (const auto& [id, b] : previous) {
            const auto it = now.find(id);
            require(it != now.end() && it->second->center.x == b->center.x && it->second->center.z == b->center.z && it->second->floors == b->floors && it->second->shape == b->shape,
                    label(*b) + " changes or vanishes by " + std::to_string(year));
        }
        require(now.size() > previous.size(), "no growth until " + std::to_string(year));
        previous = std::move(now);
    }
}

void districts_shape_their_buildings() {
    double wealth_glass = 0.0, wealth_other = 0.0;
    std::size_t glass = 0, other = 0, years = 0;
    std::set<std::string> materials;
    for (const auto& city : sample_cities()) {
        require(city.city->districts.size() >= 6, "too few districts");
        for (const auto& d : city.city->districts) require(d.density > 0.0f && d.wealth >= 0.0f && d.wealth <= 1.0f && d.founded_year > 1000, "district without a profile");
        std::set<uint32_t> known;
        for (const auto& b : city.city->buildings) {
            require(b.construction_year >= 1500 && b.construction_year <= 2100, label(b) + ": built in " + std::to_string(b.construction_year));
            if (known.insert(b.construction_year).second) ++years;
            materials.insert(b.facade_material);
            if (b.facade_material == "glass") require(b.construction_year >= 1945, label(b) + ": a glass front of " + std::to_string(b.construction_year));
        }
    }
    require(years > 60 && materials.size() == 4, "the buildings are all alike: " + std::to_string(years) + " years, " + std::to_string(materials.size()) + " materials");
    const auto downtown = with_layer(make_world(flat), "zone_paint", [](float, float) { return 1.0f; });
    for (int seed = 0; seed < 3; ++seed) {
        const auto city = run_op("city.generate_buildings", downtown, {{"max_buildings", int64_t{1000}}, {"seed", int64_t{seed * 13}}, {"parking_lots", false}});
        for (const auto& b : city.city->buildings) {
            if (b.construction_year < 1945 || b.civic_kind != CivicLandmarkKind::None || b.is_landmark) continue;
            (b.facade_material == "glass" ? wealth_glass : wealth_other) += b.wealth;
            ++(b.facade_material == "glass" ? glass : other);
        }
    }
    require(glass > 50 && other > 50 && wealth_glass / static_cast<double>(glass) > wealth_other / static_cast<double>(other), "wealth has no effect on the facades: " + std::to_string(glass) + " glass, " + std::to_string(other) + " other");
}

void car_parks_are_flat_and_paved() {
    std::size_t lots = 0;
    for (const auto& city : sample_cities()) {
        const auto road = city.heightfield->layer("road_mask");
        for (const auto& p : city.city->parking_lots) {
            ++lots;
            require(p.stall_count >= 4, "a car park of " + std::to_string(p.stall_count) + " stalls");
            const float c = std::cos(p.yaw_rad), s = std::sin(p.yaw_rad);
            for (const float u : {-0.4f, 0.0f, 0.4f}) {
                for (const float v : {-0.4f, 0.0f, 0.4f}) {
                    const float x = p.center.x + u * p.width_m * c - v * p.depth_m * s, z = p.center.z + u * p.width_m * s + v * p.depth_m * c;
                    require(std::abs(ground_at(*city.heightfield, x, z) - p.center.y) < 0.6f, "a car park on uneven ground: " + std::to_string(ground_at(*city.heightfield, x, z)) + " instead of " + std::to_string(p.center.y));
                    const auto i = static_cast<std::size_t>(std::lround(z / city.heightfield->cell_size_z())) * city.heightfield->width + static_cast<std::size_t>(std::lround(x / city.heightfield->cell_size_x()));
                    require((*road)[i] > 0.9f, "a car park that is not paved in road_mask");
                }
            }
        }
    }
    require(lots >= 5, "too few car parks");
    const auto none = run_op("city.generate_buildings", make_world(flat), {{"max_buildings", int64_t{300}}, {"parking_lots", false}});
    require(none.city->parking_lots.empty(), "parking_lots = false is ignored");
}

void dwellings_and_offices_are_complete() {
    std::size_t flats = 0, meeting = 0, restrooms = 0, basements = 0, attics = 0, lifts = 0, multi = 0, complete = 0;
    for (const auto& city : sample_cities()) {
        for (const auto& b : city.city->buildings) {
            std::set<uint32_t> levels;
            const bool is_house = b.zone == BuildingZone::Residential && b.shape != BuildingFootprintShape::Polygonal;
            std::set<std::string> house;
            for (const auto& fp : b.floorplans) {
                require(levels.insert(fp.floor_index).second, label(b) + ": two plans of one level");
                if (fp.elevation_y < b.center.y - 1.0f) ++basements;
                if (b.has_attic && fp.floor_index == b.floors) ++attics;
                std::map<int32_t, std::set<RoomType>> units;
                std::map<int32_t, std::set<std::string>> equipment;
                for (const auto& r : fp.rooms) {
                    for (const auto& f : r.furniture) house.insert(f.kind);
                    if (r.apartment_id >= 0) {
                        units[r.apartment_id].insert(r.type);
                        for (const auto& f : r.furniture) equipment[r.apartment_id].insert(f.kind);
                    }
                    restrooms += r.type == RoomType::Restroom ? 1u : 0u;
                    meeting += r.type == RoomType::MeetingRoom ? 1u : 0u;
                    require(!r.floor_finish.empty() && !r.wall_finish.empty(), label(b) + ": a room without finish");
                }
                std::size_t homes = 0;
                for (const auto& [id, types] : units) {
                    if (!types.count(RoomType::Bedroom) && !types.count(RoomType::LivingRoom)) continue;
                    ++homes;
                    const auto& has = equipment[id];
                    complete += is_house || (types.count(RoomType::Bathroom) && has.count("bed") && has.count("stove") && has.count("toilet")) ? 1u : 0u;
                }
                flats += homes;
                multi += homes >= 2 ? 1u : 0u;
            }
            if (is_house && b.civic_kind == CivicLandmarkKind::None) {
                require(house.count("bed") && house.count("stove") && house.count("toilet"), label(b) + ": a house without a bed, a kitchen or a bathroom");
            }
            require(levels.size() == static_cast<std::size_t>(b.floors) + b.basement_floors + (b.has_attic ? 1u : 0u), label(b) + ": missing level");
            std::map<bool, std::set<std::pair<int, int>>> shafts;
            for (const auto& core : b.vertical_cores) {
                shafts[core.is_elevator].insert({static_cast<int>(std::lround(core.min_x * 100)), static_cast<int>(std::lround(core.min_z * 100))});
                lifts += core.is_elevator ? 1u : 0u;
            }
            for (const auto& [lift, at] : shafts) {
                (void)lift;
                require(at.size() == 1, label(b) + ": stairs or lift not aligned from floor to floor");
            }
        }
    }
    require(complete * 100 >= flats * 97, "only " + std::to_string(complete) + " of " + std::to_string(flats) + " dwellings have a bed, a kitchen and a bathroom");
    require(flats > 300 && multi > 100 && meeting > 20 && restrooms > 20 && basements > 20 && attics > 20 && lifts > 100,
            "flats " + std::to_string(flats) + ", floors with several " + std::to_string(multi) + ", meeting rooms " + std::to_string(meeting) + ", basements " + std::to_string(basements) + ", attics " +
                std::to_string(attics) + ", lifts " + std::to_string(lifts));
}

void furniture_fits_its_room() {
    std::size_t items = 0;
    std::map<RoomType, std::set<std::string>> kinds;
    for (const auto& city : sample_cities()) {
        for (std::size_t k = 0; k < city.city->buildings.size(); k += 2) {
            const auto& b = city.city->buildings[k];
            for (const auto& fp : b.floorplans) {
                for (const auto& r : fp.rooms) {
                    struct Box { float x, z, hx, hz, c, s, y0, y1; const std::string* kind; };
                    std::vector<Box> boxes;
                    for (const auto& f : r.furniture) {
                        ++items;
                        kinds[r.type].insert(f.kind);
                        const float y0 = f.local_pos.y;
                        boxes.push_back({f.local_pos.x, f.local_pos.z, f.size.x * 0.5f, f.size.z * 0.5f, std::cos(f.local_yaw), std::sin(f.local_yaw), y0, y0 + f.size.y, &f.kind});
                    }
                    auto overlap = [](const Box& a, const Box& o) {
                        if (a.y1 < o.y0 + 0.02f || o.y1 < a.y0 + 0.02f) return false;
                        const float axes[4][2] = {{a.c, a.s}, {-a.s, a.c}, {o.c, o.s}, {-o.s, o.c}};
                        for (const auto& ax : axes) {
                            auto reach = [&](const Box& q) { return std::abs(q.c * ax[0] + q.s * ax[1]) * q.hx + std::abs(-q.s * ax[0] + q.c * ax[1]) * q.hz; };
                            if (std::abs((a.x - o.x) * ax[0] + (a.z - o.z) * ax[1]) > reach(a) + reach(o) - 0.02f) return false;
                        }
                        return true;
                    };
                    for (std::size_t i = 0; i < boxes.size(); ++i) {
                        for (std::size_t j = i + 1; j < boxes.size(); ++j) {
                            require(!overlap(boxes[i], boxes[j]), label(b) + ": " + *boxes[i].kind + " overlaps " + *boxes[j].kind + " in room type " + std::to_string(static_cast<int>(r.type)));
                        }
                        require(boxes[i].x > r.min_x && boxes[i].x < r.max_x && boxes[i].z > r.min_z && boxes[i].z < r.max_z, label(b) + ": furniture outside its room");
                    }
                    for (const auto& d : b.interior_doors) {
                        if (d.room_a != r.id && d.room_b != r.id) continue;
                        const std::string door = "door";
                        const Box sweep{d.local_pos.x, d.local_pos.z, d.along_x ? d.width_m * 0.5f : 0.45f, d.along_x ? 0.45f : d.width_m * 0.5f, 1.0f, 0.0f, d.local_pos.y, d.local_pos.y + 2.0f, &door};
                        for (const auto& f : boxes) {
                            require(!overlap(f, sweep), label(b) + ": " + *f.kind + " blocks a door");
                        }
                    }
                }
            }
        }
    }
    require(items > 20000, "too little furniture: " + std::to_string(items));
    require(kinds[RoomType::Bedroom].count("bed") == 1 && kinds[RoomType::Kitchen].size() >= 3 && kinds[RoomType::Bathroom].size() >= 3 && kinds[RoomType::MeetingRoom].count("table") == 1,
            "rooms without their furniture");
}

double signed_volume(const std::vector<Vec3f>& pos, const std::vector<uint32_t>& idx, const Vec3f& origin) {
    double v = 0.0;
    for (std::size_t t = 0; t + 2 < idx.size(); t += 3) {
        const Vec3f a = pos[idx[t]] - origin, b = pos[idx[t + 1]] - origin, c = pos[idx[t + 2]] - origin;
        v += static_cast<double>(a.x * (b.y * c.z - b.z * c.y) + a.y * (b.z * c.x - b.x * c.z) + a.z * (b.x * c.y - b.y * c.x));
    }
    return v / 6.0;
}

void elements_agree_with_the_mesh() {
    std::set<BuildingFootprintShape> shapes;
    std::set<RoofStyle> roofs;
    for (const auto& city : sample_cities()) {
        for (std::size_t k = 0; k < city.city->buildings.size(); k += 6) {
            const BuildingSpec& b = city.city->buildings[k];
            shapes.insert(b.shape);
            roofs.insert(b.roof_style);
            auto layout = std::make_shared<CityLayout>();
            layout->buildings.push_back(b);
            GeometryContainer one;
            one.city = layout;
            const auto mesh = run_op("city.to_mesh", one, {{"include_furniture", false}, {"include_finishes", false}, {"include_site", false}});
            double expected = 0.0;
            for (const auto& e : build_structural_elements(b)) expected += structural_element_volume(e);
            const double got = std::abs(signed_volume(*mesh.mesh->positions, *mesh.mesh->indices, b.center));
            require(expected > 10.0 && std::abs(got - expected) < expected * 0.01, label(b) + ": elements " + std::to_string(expected) + " m3, mesh " + std::to_string(got) + " m3");
        }
    }
    require(shapes.size() >= 6 && roofs.size() == 6, "shapes or roofs are not covered");
}

// Half spaces of an element in world space, each pushed out by `grow`
std::vector<std::pair<Vec3f, float>> half_spaces(const StructuralElement& e, const Vec3f& origin, float grow) {
    std::vector<std::pair<Vec3f, float>> out;
    const float c = std::cos(e.yaw_rad), s = std::sin(e.yaw_rad);
    auto add = [&](const Vec3f& n, float d) {
        const Vec3f w{n.x * c - n.z * s, n.y, n.x * s + n.z * c}, o = e.world_center - origin;
        out.push_back({w, d + w.x * o.x + w.y * o.y + w.z * o.z + grow});
    };
    add({1, 0, 0}, e.half_extents.x);
    add({-1, 0, 0}, e.half_extents.x);
    add({0, 1, 0}, e.half_extents.y);
    add({0, -1, 0}, e.half_extents.y);
    add({0, 0, 1}, e.half_extents.z);
    add({0, 0, -1}, e.half_extents.z);
    for (const auto& p : e.clip_planes) add(p.normal, p.distance);
    return out;
}

// True when the two solids are at most `gap` apart: successive projections onto the half spaces of both.
bool touching(const StructuralElement& a, const StructuralElement& b, float gap) {
    auto h = half_spaces(a, a.world_center, gap * 0.5f);
    const auto hb = half_spaces(b, a.world_center, gap * 0.5f);
    h.insert(h.end(), hb.begin(), hb.end());
    Vec3f p = (b.world_center - a.world_center) * 0.5f;
    for (int it = 0; it < 400; ++it) {
        float worst = 0.0f;
        for (const auto& [n, d] : h) {
            const float over = n.x * p.x + n.y * p.y + n.z * p.z - d;
            if (over <= 0.0f) continue;
            worst = std::max(worst, over);
            p = p - n * over;
        }
        if (worst < 1e-3f) return true;
    }
    return false;
}

void load_paths_reach_the_foundation() {
    std::set<BuildingFootprintShape> shapes;
    for (const auto& city : sample_cities()) {
        for (std::size_t k = 0; k < city.city->buildings.size(); k += 17) {
            const BuildingSpec& b = city.city->buildings[k];
            shapes.insert(b.shape);
            const auto e = build_structural_elements(b);
            std::vector<std::size_t> todo;
            std::vector<uint8_t> seen(e.size(), 0u);
            for (std::size_t i = 0; i < e.size(); ++i) {
                if (e[i].kind == StructuralKind::ExteriorWall && e[i].world_center.y - e[i].half_extents.y < b.center.y - 0.5f) {
                    seen[i] = 1u;
                    todo.push_back(i);
                }
            }
            require(!todo.empty(), label(b) + ": no wall below the ground");
            while (!todo.empty()) {
                const std::size_t i = todo.back();
                todo.pop_back();
                const float ri = length(e[i].half_extents);
                for (std::size_t j = 0; j < e.size(); ++j) {
                    if (seen[j] || length(e[i].world_center - e[j].world_center) > ri + length(e[j].half_extents) + 0.05f) continue;
                    if (!touching(e[i], e[j], 0.05f)) continue;
                    seen[j] = 1u;
                    todo.push_back(j);
                }
            }
            for (std::size_t i = 0; i < e.size(); ++i) {
                require(seen[i] == 1u, label(b) + ": an element of kind " + std::to_string(static_cast<int>(e[i].kind)) + " on floor " + std::to_string(e[i].floor_index) + " hangs in the air, half size " +
                                           std::to_string(e[i].half_extents.x) + " " + std::to_string(e[i].half_extents.y) + " " + std::to_string(e[i].half_extents.z));
            }
        }
    }
    require(shapes.size() >= 5, "shapes are not covered");
}

void same_seed_same_city() {
    const auto world = make_world(rolling);
    const Params p{{"max_buildings", int64_t{200}}, {"seed", int64_t{12}}};
    const auto a = run_op("city.to_mesh", run_op("city.generate_buildings", world, p));
    GeometryContainer serial[2]; // Loops nested in a parallel_for run on one thread
    parallel_for(0, 2, 1, [&](std::size_t begin, std::size_t) { serial[begin] = run_op("city.to_mesh", run_op("city.generate_buildings", world, p)); });
    const auto& b = serial[1];
    require(a.mesh->indices->size() == b.mesh->indices->size() && *a.mesh->indices == *b.mesh->indices, "the triangles depend on the thread count");
    for (std::size_t i = 0; i < a.mesh->positions->size(); ++i) {
        const Vec3f &u = (*a.mesh->positions)[i], &v = (*b.mesh->positions)[i];
        require(u.x == v.x && u.y == v.y && u.z == v.z, "the vertices depend on the thread count");
    }
}

void roof_details_follow_the_outline() {
    const auto city = run_op("city.generate_buildings", make_world([](float, float) { return 0.0f; }));
    std::set<BuildingFootprintShape> shapes;
    std::size_t checked = 0;
    for (const auto& b : city.city->buildings) {
        if (!shapes.insert(b.shape).second && checked > 60u) continue;
        ++checked;
        GeometryContainer one;
        auto layout = std::make_shared<CityLayout>();
        layout->buildings = {b};
        one.city = layout;
        const auto out = run_op("geo.for_each_building", one);
        if (!out.mesh || !out.mesh->positions) continue;
        std::vector<std::vector<Vec3f>> grown;
        for (const auto& t : building_tiers(b)) grown.push_back(offset_polygon_xz(t.outline, -1.75f));
        for (const auto& w : *out.mesh->positions) {
            const float c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad), dx = w.x - b.center.x, dz = w.z - b.center.z;
            const float x = dx * c + dz * s, z = -dx * s + dz * c;
            bool inside = false;
            for (const auto& g : grown) inside = inside || g.empty() || point_in_poly_xz(x, z, g);
            require(inside, "a roof, chimney or balcony floats beside building " + std::to_string(b.id));
        }
    }
    require(shapes.size() >= 3u, "not enough building shapes to check");
}

void triangle_budget_drops_details_first() {
    const auto city = run_op("city.generate_buildings", make_world([](float, float) { return 0.0f; }), {{"max_buildings", int64_t{200}}});
    const auto full = run_op("city.to_mesh", city, {{"max_triangles", int64_t{0}}});
    const auto n = static_cast<int64_t>(full.mesh->triangle_count());
    require(!full.metadata.count("city_mesh_left_out"), "something is missing without a limit");
    const auto less = run_op("city.to_mesh", city, {{"max_triangles", n * 8 / 10}});
    require(less.metadata.count("city_mesh_left_out") && less.metadata.at("city_mesh_left_out").starts_with("furniture"), "the furniture was not dropped first");
    require(static_cast<int64_t>(less.mesh->triangle_count()) < n * 9 / 10, "the mesh is still over its budget");
    const auto shell = run_op("city.to_mesh", city, {{"max_triangles", int64_t{1}}});
    require(shell.metadata.at("city_mesh_left_out") == "furniture, finishes, interiors" && shell.mesh->triangle_count() > 1000u, "the shells must remain");
}

void hilly_city_is_usable() {
    for (int seed = 1; seed <= 4; ++seed) {
        mcp::Session session;
        auto& g = session.graph();
        const auto& reg = session.registry();
        const auto t = g.add_node("terrain.generate_gpu", reg), r = g.add_node("roads.generate_network", reg), l = g.add_node("roads.grade_terrain", reg), c = g.add_node("city.generate_buildings", reg);
        g.set_param(t, "prefer_gpu", false);
        g.set_param(r, "seed", int64_t{seed});
        g.set_param(c, "seed", int64_t{seed});
        g.set_param(c, "max_buildings", int64_t{2000});
        g.connect(t, 0, r, 0);
        g.connect(r, 0, l, 0);
        g.connect(l, 0, c, 0);
        const auto rep = session.cook(c);
        require(rep.ok, rep.error);
        const auto& all = rep.output.city->buildings;
        const auto& hf = *rep.output.heightfield;
        const auto col = hf.layer("height");
        require(all.size() > 60u && col != nullptr, "no city on the hills");
        std::string bad;
        for (std::size_t i = 0; i < all.size(); ++i) {
            for (std::size_t j = i + 1; j < all.size(); ++j) {
                if (std::hypot(all[i].center.x - all[j].center.x, all[i].center.z - all[j].center.z) < 60.0f && outlines_overlap(all[i], all[j], 0.03f)) bad += "\n  " + label(all[i]) + " overlaps " + label(all[j]);
            }
            const Vec3f e = all[i].entrance_world_pos;
            const float fx = e.x / hf.world_size_x * static_cast<float>(hf.width - 1u), fz = e.z / hf.world_size_z * static_cast<float>(hf.height - 1u);
            const auto x = static_cast<uint32_t>(fx), z = static_cast<uint32_t>(fz);
            const float tx = fx - static_cast<float>(x), tz = fz - static_cast<float>(z);
            const auto at = [&](uint32_t dx, uint32_t dz) { return (*col)[static_cast<std::size_t>(std::min(z + dz, hf.height - 1u)) * hf.width + std::min(x + dx, hf.width - 1u)]; };
            const float ground = (at(0, 0) * (1.0f - tx) + at(1, 0) * tx) * (1.0f - tz) + (at(0, 1) * (1.0f - tx) + at(1, 1) * tx) * tz;
            if (std::abs(ground - e.y) > 1.5f) bad += "\n  entrance of " + label(all[i]) + " is " + std::to_string(e.y - ground) + " m above the ground";
        }
        require(bad.empty(), "seed " + std::to_string(seed) + bad);
    }
}

} // namespace

int main(int argc, char** argv) {
    return sx::test::run_cases({
        {"rooms_are_reachable", rooms_are_reachable},
        {"walks_are_clear", walks_are_clear},
        {"walls_and_slabs_match_the_plan", walls_and_slabs_match_the_plan},
        {"foundations_reach_the_ground", foundations_reach_the_ground},
        {"steep_lots_stay_empty", steep_lots_stay_empty},
        {"retaining_walls_hold_the_platforms", retaining_walls_hold_the_platforms},
        {"rooms_stay_inside_the_outline", rooms_stay_inside_the_outline},
        {"painted_zones_are_honoured", painted_zones_are_honoured},
        {"max_buildings_is_spread_and_reported", max_buildings_is_spread_and_reported},
        {"kit_roles_and_scales", kit_roles_and_scales},
        {"grammar_changes_the_mesh", grammar_changes_the_mesh},
        {"large_blocks_are_cut_by_alleys", large_blocks_are_cut_by_alleys},
        {"footprints_never_overlap", footprints_never_overlap},
        {"destroyed_buildings_are_skipped", destroyed_buildings_are_skipped},
        {"entrances_use_the_nearest_sidewalk", entrances_use_the_nearest_sidewalk},
        {"the_city_grows_with_the_year", the_city_grows_with_the_year},
        {"districts_shape_their_buildings", districts_shape_their_buildings},
        {"car_parks_are_flat_and_paved", car_parks_are_flat_and_paved},
        {"dwellings_and_offices_are_complete", dwellings_and_offices_are_complete},
        {"furniture_fits_its_room", furniture_fits_its_room},
        {"elements_agree_with_the_mesh", elements_agree_with_the_mesh},
        {"load_paths_reach_the_foundation", load_paths_reach_the_foundation},
        {"same_seed_same_city", same_seed_same_city},
        {"roof_details_follow_the_outline", roof_details_follow_the_outline},
        {"triangle_budget_drops_details_first", triangle_budget_drops_details_first},
        {"hilly_city_is_usable", hilly_city_is_usable},
    }, argc, argv);
}
