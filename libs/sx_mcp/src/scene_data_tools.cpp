#include "sx/mcp/session.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string_view>

// Operations that describe the city and destruction data of a cooked graph. Lists are paged: every answer stays small
// enough for a language model, whatever the size of the scene.

namespace sx::mcp {

namespace {

using cymcp::Error;
using cymcp::Json;

template <std::size_t N>
std::string_view enum_name(const std::array<std::string_view, N>& names, std::size_t value) {
    return value < N ? names[value] : std::string_view("unknown");
}

constexpr std::array<std::string_view, 6> kZones{"downtown", "commercial", "residential", "industrial", "park", "historic"};
constexpr std::array<std::string_view, 7> kShapes{"rectangular", "l_shape", "u_courtyard", "cylindrical", "stepped_tower",
                                                  "industrial_hall", "polygonal"};
constexpr std::array<std::string_view, 6> kRoofs{"flat_parapet", "gable", "hip", "mansard", "dome_crown", "sawtooth"};
constexpr std::array<std::string_view, 6> kCivic{"none", "cathedral", "city_hall", "stadium", "train_station", "construction_site"};
constexpr std::array<std::string_view, 17> kRooms{
    "lobby", "corridor", "stairwell", "living_room", "kitchen", "bedroom", "bathroom", "office", "shop", "storage",
    "hallway", "elevator", "basement", "attic", "dining_room", "meeting_room", "restroom"};
constexpr std::array<std::string_view, 9> kStructure{"exterior_wall", "load_bearing_wall", "partition", "floor_slab", "roof_slab",
                                                     "column", "glazing", "stair", "furniture"};

template <class E>
std::size_t index_of(E value) {
    return static_cast<std::size_t>(value);
}

// Millimetre precision: the digits beyond only make the answer longer.
double rounded(double v) {
    return std::isfinite(v) ? std::round(v * 1000.0) / 1000.0 : 0.0;
}
Json vec(const Vec3f& v) {
    return Json::array({rounded(v.x), rounded(v.y), rounded(v.z)});
}

// Items [offset, offset + limit) of a filtered list of `count` elements.
template <class Keep, class Describe>
Json page(const Json& args, std::size_t count, std::size_t default_limit, Keep&& keep, Describe&& describe) {
    const auto offset = args.value("offset", std::size_t{0});
    const auto limit = args.value("limit", default_limit);
    Json items = Json::array();
    std::size_t total = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!keep(i)) continue;
        if (total >= offset && total - offset < limit) items.push_back(describe(i));
        ++total;
    }
    const std::size_t next = offset + items.size();
    return {{"total", total}, {"offset", offset}, {"next_offset", next < total && !items.empty() ? Json(next) : Json()}, {"items", std::move(items)}};
}

Json object_schema(Json properties, Json required = Json::array()) {
    properties["target_node"] = {{"type", "integer"}, {"minimum", 0}};
    return {{"type", "object"}, {"properties", std::move(properties)}, {"required", std::move(required)}, {"additionalProperties", false}};
}

Json paged_schema(Json properties, int max_limit, Json required = Json::array()) {
    properties["offset"] = {{"type", "integer"}, {"minimum", 0}};
    properties["limit"] = {{"type", "integer"}, {"minimum", 1}, {"maximum", max_limit}};
    return object_schema(std::move(properties), std::move(required));
}

template <std::size_t N>
Json enum_schema(const std::array<std::string_view, N>& names) {
    Json values = Json::array();
    for (const auto name : names) values.push_back(name);
    return {{"type", "string"}, {"enum", std::move(values)}};
}

std::size_t room_count(const BuildingSpec& b) {
    std::size_t n = 0;
    for (const auto& plan : b.floorplans) n += plan.rooms.size();
    return n;
}

Json building_row(const CityLayout& city, std::size_t i) {
    const auto& b = city.buildings[i];
    return {
        {"index", i},
        {"id", b.id},
        {"district_id", b.district_id},
        {"zone", enum_name(kZones, index_of(b.zone))},
        {"civic", enum_name(kCivic, index_of(b.civic_kind))},
        {"center", vec(b.center)},
        {"width_m", rounded(b.width_m)},
        {"depth_m", rounded(b.depth_m)},
        {"height_m", rounded(static_cast<double>(b.floors) * b.floor_height_m)},
        {"floors", b.floors},
        {"basement_floors", b.basement_floors},
        {"construction_year", b.construction_year == 0 ? Json() : Json(b.construction_year)},
        {"wealth", rounded(b.wealth)},
        {"facade_material", b.facade_material},
        {"rooms", room_count(b)},
        {"doors", b.interior_doors.size()},
        {"destroyed", b.is_destroyed},
    };
}

// Statistics of a group of buildings.
struct BuildingStats {
    std::size_t buildings = 0, destroyed = 0, rooms = 0;
    uint64_t floors = 0;
    uint32_t max_floors = 0, oldest = 0, newest = 0;
    double wealth = 0.0;

    void add(const BuildingSpec& b) {
        ++buildings;
        destroyed += b.is_destroyed ? 1u : 0u;
        rooms += room_count(b);
        floors += b.floors;
        max_floors = std::max(max_floors, b.floors);
        wealth += b.wealth;
        if (b.construction_year != 0) {
            oldest = oldest == 0 ? b.construction_year : std::min(oldest, b.construction_year);
            newest = std::max(newest, b.construction_year);
        }
    }
    void write(Json& out) const {
        const double n = static_cast<double>(std::max<std::size_t>(1, buildings));
        out["buildings"] = buildings;
        out["destroyed_buildings"] = destroyed;
        out["rooms"] = rooms;
        out["mean_floors"] = rounded(static_cast<double>(floors) / n);
        out["max_floors"] = max_floors;
        out["mean_wealth"] = rounded(wealth / n);
        out["oldest_year"] = oldest == 0 ? Json() : Json(oldest);
        out["newest_year"] = newest == 0 ? Json() : Json(newest);
    }
};

Json piece_row(const FracturePiece& p, std::size_t i) {
    return {
        {"index", i},
        {"material", p.material},
        {"structure", enum_name(kStructure, index_of(p.structural_kind))},
        {"building_index", p.building_index},
        {"event_index", p.event_index},
        {"release_frame", p.dynamic_release_frame},
        {"level", p.fracture_level},
        {"mass_kg", rounded(p.mass_kg)},
        {"size_m", vec(p.half_extents * 2.0f)},
        {"initial_pos", vec(p.initial_pos)},
        {"final_pos", vec(p.final_pos)},
        {"anchored", p.is_static_anchor},
        {"char", rounded(p.char_amount)},
    };
}

} // namespace

void Session::register_scene_data_operations(cymcp::Registry& out_registry) {
    using cymcp::CallContext;
    const auto add = [&](std::string name, std::string description, Json schema, std::function<Json(const Json&)> handler) {
        add_operation(out_registry, {std::move(name), std::move(description), std::move(schema), {{"type", "object"}}, false,
                                     [handler = std::move(handler)](const Json& args, const CallContext&) { return handler(args); }});
    };
    const auto cooked_city = [this](const Json& args) {
        const auto report = cook(args.value("target_node", graph::NodeId{0}));
        if (!report.ok) throw Error("CookError", report.error);
        if (!report.output.city) throw Error("NoCity", "This node outputs no city: add city.generate_buildings upstream");
        return report.output.city;
    };
    const auto cooked_destruction = [this](const Json& args) {
        const auto report = cook(args.value("target_node", graph::NodeId{0}));
        if (!report.ok) throw Error("CookError", report.error);
        if (!report.output.destruction)
            throw Error("NoDestruction", "This node outputs no destruction: add physics.fracture_and_destroy or physics.material_fracture upstream");
        return report.output.destruction;
    };
    const Json index{{"type", "integer"}, {"minimum", 0}};

    add("city.summary",
        "Totals of the cooked city: districts, blocks, parcels, buildings by zone, floors, rooms, years, wealth and destroyed buildings.",
        object_schema(Json::object()), [cooked_city](const Json& args) {
            const auto city = cooked_city(args);
            BuildingStats all;
            std::map<std::string, std::size_t> zones;
            std::size_t doors = 0;
            for (const auto& b : city->buildings) {
                all.add(b);
                ++zones[std::string(enum_name(kZones, index_of(b.zone)))];
                doors += b.interior_doors.size();
            }
            Json out{{"districts", city->districts.size()}, {"blocks", city->blocks.size()}, {"parcels", city->parcels.size()},
                     {"street_props", city->street_props.size()}, {"interior_doors", doors}, {"buildings_by_zone", zones}};
            all.write(out);
            return out;
        });

    add("city.list_districts",
        "Districts of the cooked city with statistics of their buildings. Paged: pass next_offset as offset to continue.",
        paged_schema(Json::object(), 200), [cooked_city](const Json& args) {
            const auto city = cooked_city(args);
            std::map<uint32_t, BuildingStats> stats;
            for (const auto& b : city->buildings) stats[b.district_id].add(b);
            return page(args, city->districts.size(), 50, [](std::size_t) { return true; }, [&](std::size_t i) {
                const auto& d = city->districts[i];
                Json row{{"id", d.id}, {"name", d.name}, {"zone", enum_name(kZones, index_of(d.zone))},
                         {"center", vec(d.center)}, {"radius_m", rounded(d.radius_m)}};
                stats[d.id].write(row);
                return row;
            });
        });

    add("city.list_buildings",
        "Buildings of the cooked city: size, floors, construction year, wealth (0..1), rooms, doors, destroyed or not. Filters combine. "
        "Paged: pass next_offset as offset to continue. `index` identifies a building in city.get_building.",
        paged_schema({{"district_id", index}, {"zone", enum_schema(kZones)}, {"destroyed", {{"type", "boolean"}}},
                      {"min_floors", index}, {"max_floors", index}, {"min_year", index}, {"max_year", index}}, 200),
        [cooked_city](const Json& args) {
            const auto city = cooked_city(args);
            const auto keep = [&](std::size_t i) {
                const auto& b = city->buildings[i];
                const bool by_year = args.contains("min_year") || args.contains("max_year");
                return (!args.contains("district_id") || args["district_id"] == b.district_id) &&
                       (!args.contains("zone") || args["zone"].get<std::string>() == enum_name(kZones, index_of(b.zone))) &&
                       (!args.contains("destroyed") || args["destroyed"] == b.is_destroyed) &&
                       b.floors >= args.value("min_floors", uint64_t{0}) && b.floors <= args.value("max_floors", UINT64_MAX) &&
                       (!by_year || (b.construction_year != 0 && b.construction_year >= args.value("min_year", uint64_t{0}) &&
                                     b.construction_year <= args.value("max_year", UINT64_MAX)));
            };
            return page(args, city->buildings.size(), 30, keep, [&](std::size_t i) { return building_row(*city, i); });
        });

    add("city.get_building",
        "One building with its floors, and its rooms with their doors. `floor` keeps one floor. Rooms are paged: pass next_offset as "
        "offset to continue. Positions of rooms and doors are in the building frame (x along the street, +z towards it).",
        paged_schema({{"index", index}, {"floor", index}, {"include_furniture", {{"type", "boolean"}}}}, 100, {"index"}),
        [cooked_city](const Json& args) {
            const auto city = cooked_city(args);
            const auto i = args.at("index").get<std::size_t>();
            if (i >= city->buildings.size())
                throw Error("NotFound", "Building " + std::to_string(i) + " does not exist (the city has " +
                                            std::to_string(city->buildings.size()) + ")");
            const auto& b = city->buildings[i];
            Json out = building_row(*city, i);
            out["shape"] = enum_name(kShapes, index_of(b.shape));
            out["roof"] = enum_name(kRoofs, index_of(b.roof_style));
            out["yaw_rad"] = rounded(b.yaw_rad);
            out["floor_height_m"] = rounded(b.floor_height_m);
            out["has_attic"] = b.has_attic;
            out["entrance"] = vec(b.entrance_world_pos);
            Json floors = Json::array();
            std::vector<std::pair<const FloorPlan*, const RoomSpec*>> rooms;
            for (const auto& plan : b.floorplans) {
                floors.push_back({{"floor", plan.floor_index}, {"elevation_m", rounded(plan.elevation_y)}, {"rooms", plan.rooms.size()}});
                if (args.contains("floor") && args["floor"] != plan.floor_index) continue;
                for (const auto& room : plan.rooms) rooms.emplace_back(&plan, &room);
            }
            out["floorplans"] = std::move(floors);
            Json cores = Json::array();
            for (const auto& c : b.vertical_cores) {
                if (args.contains("floor") && args["floor"] != c.from_floor) continue;
                if (cores.size() == 100) break;
                cores.push_back({{"kind", c.is_elevator ? "elevator" : "stairs"}, {"from_floor", c.from_floor}, {"steps", c.step_count},
                                 {"min", {rounded(c.min_x), rounded(c.min_z)}}, {"max", {rounded(c.max_x), rounded(c.max_z)}}});
            }
            out["vertical_cores"] = std::move(cores);
            const bool with_furniture = args.value("include_furniture", false);
            out["rooms_page"] = page(args, rooms.size(), 30, [](std::size_t) { return true; }, [&](std::size_t r) {
                const auto& [plan, room] = rooms[r];
                Json doors = Json::array();
                for (const auto& d : b.interior_doors) {
                    if (d.floor_index != plan->floor_index || (d.room_a != room->id && d.room_b != room->id)) continue;
                    doors.push_back({{"to_room", d.is_exterior ? Json() : Json(d.room_a == room->id ? d.room_b : d.room_a)},
                                     {"pos", vec(d.local_pos)}, {"width_m", rounded(d.width_m)}});
                }
                Json row{{"id", room->id}, {"floor", plan->floor_index}, {"type", enum_name(kRooms, index_of(room->type))},
                         {"apartment_id", room->apartment_id}, {"area_m2", rounded(room->area_m2())},
                         {"min", {rounded(room->min_x), rounded(room->min_z)}}, {"max", {rounded(room->max_x), rounded(room->max_z)}},
                         {"connected_rooms", room->connected_rooms}, {"doors", std::move(doors)}};
                if (with_furniture) {
                    Json furniture = Json::array();
                    for (const auto& f : room->furniture)
                        furniture.push_back({{"kind", f.kind}, {"pos", vec(f.local_pos)}, {"yaw_rad", rounded(f.local_yaw)}, {"size", vec(f.size)}});
                    row["furniture"] = std::move(furniture);
                } else {
                    row["furniture_count"] = room->furniture.size();
                }
                return row;
            });
            return out;
        });

    add("destruction.summary",
        "Totals of the cooked destruction: events, pieces by material, frames, duration, broken links, debris and destroyed buildings.",
        object_schema(Json::object()), [cooked_destruction](const Json& args) {
            const auto scene = cooked_destruction(args);
            std::map<std::string, std::size_t> materials;
            double mass = 0.0;
            std::size_t moved = 0;
            for (const auto& p : scene->pieces) {
                ++materials[p.material];
                mass += p.mass_kg;
                const Vec3f d = p.final_pos - p.initial_pos;
                moved += d.x * d.x + d.y * d.y + d.z * d.z > 0.0025f ? 1u : 0u; // 5 cm
            }
            Json buildings = Json::array();
            for (const auto b : scene->destroyed_buildings) {
                if (buildings.size() == 200) break;
                buildings.push_back(b);
            }
            return Json{{"events", scene->events.size()}, {"pieces", scene->pieces.size()}, {"pieces_by_material", materials},
                        {"moved_pieces", moved}, {"total_mass_kg", rounded(mass)}, {"frames", scene->sim_frames},
                        {"dt_s", static_cast<double>(scene->dt)}, {"duration_s", rounded(static_cast<double>(scene->dt) * scene->sim_frames)},
                        {"constraints", scene->constraints.size()}, {"broken_constraints", scene->broken_constraint_count()},
                        {"debris", scene->debris_positions.size()}, {"fracture_pattern", scene->fracture_pattern},
                        {"destroyed_building_count", scene->destroyed_buildings.size()}, {"destroyed_building_indices", std::move(buildings)}};
        });

    add("destruction.list_events",
        "Causes of damage (blast, collapse, earthquake, fire, flood, impact) with their start frame and the pieces each one released. "
        "Paged: pass next_offset as offset to continue.",
        paged_schema(Json::object(), 200), [cooked_destruction](const Json& args) {
            const auto scene = cooked_destruction(args);
            std::vector<std::size_t> released(scene->events.size());
            for (const auto& p : scene->pieces)
                if (p.event_index < released.size()) ++released[p.event_index];
            return page(args, scene->events.size(), 50, [](std::size_t) { return true; }, [&](std::size_t i) {
                const auto& e = scene->events[i];
                return Json{{"index", i}, {"kind", e.kind}, {"position", vec(e.position)}, {"radius_m", rounded(e.radius_m)},
                            {"magnitude", rounded(e.magnitude)}, {"start_frame", e.start_frame}, {"pieces", released[i]}};
            });
        });

    add("destruction.list_pieces",
        "Pieces of the cooked destruction: material, structural role, building, event, mass, size, first and last position. Filters combine. "
        "Paged: pass next_offset as offset to continue. `index` identifies a piece in destruction.get_frames.",
        paged_schema({{"building_index", {{"type", "integer"}, {"minimum", -1}}}, {"event_index", index}, {"material", {{"type", "string"}}}}, 200),
        [cooked_destruction](const Json& args) {
            const auto scene = cooked_destruction(args);
            const auto keep = [&](std::size_t i) {
                const auto& p = scene->pieces[i];
                return (!args.contains("building_index") || args["building_index"] == p.building_index) &&
                       (!args.contains("event_index") || args["event_index"] == p.event_index) &&
                       (!args.contains("material") || args["material"] == p.material);
            };
            return page(args, scene->pieces.size(), 30, keep, [&](std::size_t i) { return piece_row(scene->pieces[i], i); });
        });

    add("destruction.get_frames",
        "Animation of up to 50 pieces: for each piece, one [x, y, z, rx, ry, rz] (metres, radians, rotation order X then Y then Z) per "
        "frame, from first_frame, every frame_step frames. At most 60 frames per answer: pass next_frame as first_frame to continue.",
        object_schema({{"pieces", {{"type", "array"}, {"items", index}, {"minItems", 1}, {"maxItems", 50}}}, {"first_frame", index},
                       {"frame_step", {{"type", "integer"}, {"minimum", 1}}}, {"max_frames", {{"type", "integer"}, {"minimum", 1}, {"maximum", 60}}}},
                      {"pieces"}),
        [cooked_destruction](const Json& args) {
            const auto scene = cooked_destruction(args);
            const std::size_t count = scene->pieces.size();
            if (scene->sim_frames == 0 || scene->frame_transforms.size() < count * scene->sim_frames)
                throw Error("NoFrames", "This destruction has no recorded animation");
            const auto first = args.value("first_frame", uint64_t{0}), step = args.value("frame_step", uint64_t{1});
            if (first >= scene->sim_frames)
                throw Error("InvalidArguments", "first_frame must be below " + std::to_string(scene->sim_frames));
            std::vector<std::size_t> frames;
            uint64_t next = first;
            const auto max_frames = args.value("max_frames", std::size_t{20});
            // The step is compared to what is left, so a huge one cannot wrap around.
            while (next < scene->sim_frames && frames.size() < max_frames) {
                frames.push_back(static_cast<std::size_t>(next));
                next = step < scene->sim_frames - next ? next + step : scene->sim_frames;
            }
            Json pieces = Json::array();
            for (const auto& requested : args.at("pieces")) {
                const auto p = requested.get<std::size_t>();
                if (p >= count)
                    throw Error("NotFound", "Piece " + std::to_string(p) + " does not exist (there are " + std::to_string(count) + ")");
                Json track = Json::array();
                for (const auto f : frames) {
                    const auto& t = scene->frame_transforms[f * count + p];
                    track.push_back({rounded(t.pos.x), rounded(t.pos.y), rounded(t.pos.z), rounded(t.rot_rad.x), rounded(t.rot_rad.y),
                                     rounded(t.rot_rad.z)});
                }
                pieces.push_back({{"index", p}, {"track", std::move(track)}});
            }
            return Json{{"total_frames", scene->sim_frames}, {"dt_s", static_cast<double>(scene->dt)}, {"frames", frames},
                        {"next_frame", next < scene->sim_frames ? Json(next) : Json()}, {"pieces", std::move(pieces)}};
        });
}

} // namespace sx::mcp
