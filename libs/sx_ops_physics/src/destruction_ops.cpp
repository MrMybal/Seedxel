#include "sx/ops/physics_ops.hpp"

#include "destruction_sim.hpp"

#include "sx/core/parallel.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sx::ops {

using namespace detail;

void register_aftermath_operators(graph::OperatorRegistry& registry);

namespace {

constexpr const char* kEventKinds = "blast, collapse, earthquake, fire, flood or impact";

bool is_event_kind(const std::string& k) {
    return k == "blast" || k == "collapse" || k == "earthquake" || k == "fire" || k == "flood" || k == "impact";
}

// What the user asked for, before it is placed on a structure.
struct EventRequest {
    DestructionEvent event;
    bool relative = true;                 // `at` is a fraction of the target box (0..1 per axis) instead of a world position
    Vec3f at{0.78f, 0.58f, 0.94f};
    float time_s = 0.0f;
};

bool read_vec3(const nlohmann::json& j, Vec3f& out) {
    if (!j.is_array() || j.size() != 3 || !j[0].is_number() || !j[1].is_number() || !j[2].is_number()) return false;
    out = {j[0].get<float>(), j[1].get<float>(), j[2].get<float>()};
    return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
}

std::string parse_events(const std::string& text, std::vector<EventRequest>& out) {
    if (text.find_first_not_of(" \t\r\n") == std::string::npos) return {};
    const auto j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_array()) return "events must be a JSON array";
    for (std::size_t i = 0; i < j.size(); ++i) {
        const auto& e = j[i];
        const std::string where = "events[" + std::to_string(i) + "]: ";
        if (!e.is_object()) return where + "expected an object";
        EventRequest r;
        r.event.kind = "blast";
        for (const auto& [key, v] : e.items()) {
            if (key == "kind") {
                if (!v.is_string() || !is_event_kind(v.get<std::string>())) return where + "kind must be " + kEventKinds;
                r.event.kind = v.get<std::string>();
            } else if (key == "position" || key == "relative") {
                if (!read_vec3(v, r.at)) return where + key + " must be [x, y, z]";
                r.relative = key == "relative";
            } else if (key == "direction") {
                if (!read_vec3(v, r.event.direction)) return where + "direction must be [x, y, z]";
            } else if (key == "radius_m" || key == "magnitude" || key == "time_s") {
                if (!v.is_number() || !(v.get<double>() >= 0.0) || v.get<double>() > 1e9) return where + key + " must be a positive number";
                (key == "radius_m" ? r.event.radius_m : key == "magnitude" ? r.event.magnitude : r.time_s) = v.get<float>();
            } else {
                return where + "unknown key '" + key + "' (expected kind, position, relative, direction, radius_m, magnitude, time_s)";
            }
        }
        out.push_back(r);
    }
    return {};
}

DestructionEvent place_event(const EventRequest& r, const Structure& s, bool real_structure, uint32_t frames) {
    DestructionEvent e = r.event;
    e.position = r.relative ? s.to_world({(r.at.x - 0.5f) * s.size.x, r.at.y * s.size.y, (r.at.z - 0.5f) * s.size.z}) : r.at;
    const float diag = len3(s.size), plan = std::sqrt(s.size.x * s.size.x + s.size.z * s.size.z);
    if (e.radius_m <= 0.0f) {
        if (e.kind == "blast") e.radius_m = real_structure ? std::max(6.0f, 0.45f * diag) : std::max(9.0f, diag * 0.85f);
        else if (e.kind == "impact") e.radius_m = std::max(3.0f, 0.2f * diag);
        else if (e.kind == "collapse") e.radius_m = 0.35f * plan;
        else if (e.kind == "fire") e.radius_m = diag;
        else e.radius_m = std::max(500.0f, 2.0f * diag);
    }
    if (e.magnitude <= 0.0f) {
        e.magnitude = e.kind == "earthquake" ? 0.6f : e.kind == "fire" ? 1.0f : e.kind == "flood" ? 2.5f : e.kind == "collapse" ? 1.0f : 180000.0f;
    }
    e.start_frame = std::min(static_cast<uint32_t>(std::lround(r.time_s * 60.0f)), frames > 1u ? frames - 2u : 0u);
    return e;
}

// Which structures an operator breaks.
struct Targets {
    std::vector<int32_t> buildings;
    const PolyMesh* mesh = nullptr;
    Structure reference; // Positions relative to the target are fractions of this box
    std::string source, error;
};

Targets find_targets(const std::vector<GeometryContainer>& inputs, int64_t building_index, bool use_input_mesh, float radius_m, std::size_t max_buildings) {
    Targets t;
    const GeometryContainer* in = inputs.empty() ? nullptr : &inputs[0];
    const bool has_mesh = in && in->mesh && in->mesh->positions && !in->mesh->positions->empty();
    const bool has_city = in && in->city && !in->city->buildings.empty();
    if (use_input_mesh && !has_mesh) {
        t.error = "use_input_mesh=1 but input 0 carries no PolyMesh";
    } else if (!use_input_mesh && (building_index < 0 || !in || in->empty())) {
        t.source = "standalone_placeholder";
    } else if (!use_input_mesh && has_city) {
        const auto& list = in->city->buildings;
        if (static_cast<uint64_t>(building_index) >= list.size()) {
            t.error = "building_index " + std::to_string(building_index) + " is out of range (the CityLayout has " + std::to_string(list.size()) + " buildings)";
            return t;
        }
        const auto& main = list[static_cast<std::size_t>(building_index)];
        if (main.is_destroyed) {
            t.error = "building " + std::to_string(building_index) + " is already destroyed (add an event to the node that destroyed it instead)";
            return t;
        }
        std::vector<std::pair<float, int32_t>> near;
        for (std::size_t i = 0; i < list.size() && radius_m > 0.0f; ++i) {
            const Vec3f d = list[i].center - main.center;
            const float dist = std::sqrt(d.x * d.x + d.z * d.z);
            if (static_cast<int64_t>(i) != building_index && !list[i].is_destroyed && dist <= radius_m) near.push_back({dist, static_cast<int32_t>(i)});
        }
        std::sort(near.begin(), near.end());
        t.buildings.push_back(static_cast<int32_t>(building_index));
        for (const auto& [d, i] : near) if (t.buildings.size() < max_buildings) t.buildings.push_back(i);
        t.reference = structure_of_building(main, t.buildings[0]);
        t.source = "city_building";
    } else if (has_mesh) {
        t.mesh = in->mesh.get();
        const Bounds3f b = t.mesh->compute_bounds();
        t.reference.base_center = {(b.min_pt.x + b.max_pt.x) * 0.5f, b.min_pt.y, (b.min_pt.z + b.max_pt.z) * 0.5f};
        t.reference.size = b.max_pt - b.min_pt;
        t.source = "input_mesh";
    } else {
        t.error = "input 0 has neither a CityLayout building nor a PolyMesh to fracture (set building_index=-1 for the standalone 12x12x10 placeholder building)";
    }
    const Structure& r = t.reference;
    for (float v : {r.base_center.x, r.base_center.y, r.base_center.z, r.size.x, r.size.y, r.size.z, r.yaw_rad}) {
        if (!std::isfinite(v)) t.error = "the fracture target has non-finite bounds";
    }
    return t;
}

Assembly build_assembly(const Targets& t, const std::vector<GeometryContainer>& inputs, const FractureSettings& cfg, const std::vector<DestructionEvent>& events) {
    Assembly a;
    a.source = t.source;
    if (t.mesh) {
        add_mesh(a, *t.mesh, cfg, events);
    } else if (t.buildings.empty()) {
        add_shell(a, t.reference, cfg, events);
        a.volume = "placeholder_12x12x10_hollow_shell";
    } else {
        for (int32_t i : t.buildings) add_building(a, inputs[0].city->buildings[static_cast<std::size_t>(i)], i, cfg, events);
        a.volume = cfg.real_structure ? "structural_elements" : "oriented_bounding_shell_of_building";
    }
    return a;
}

// Drops the triangles of `mesh` that belong to the given buildings: a city mesh made before the destruction still holds
// them whole.
std::shared_ptr<const PolyMesh> without_buildings(const std::shared_ptr<const PolyMesh>& mesh, const CityLayout& city, const std::vector<int32_t>& removed) {
    if (!mesh || !mesh->positions || !mesh->indices || removed.empty()) return mesh;
    struct Zone { Vec3f mn, mx, center; float c, s; };
    std::vector<Zone> zones;
    for (int32_t i : removed) {
        const auto& b = city.buildings[static_cast<std::size_t>(i)];
        Zone z{};
        b.local_footprint_bounds(z.mn.x, z.mx.x, z.mn.z, z.mx.z);
        const float height = static_cast<float>(b.floors) * b.floor_height_m;
        z.mn = {z.mn.x - 0.7f, -b.foundation_depth_m - static_cast<float>(b.basement_floors) * b.floor_height_m - 0.5f, z.mn.z - 0.7f};
        z.mx = {z.mx.x + 0.7f, height + 0.5f * std::max(b.width_m, b.depth_m) + 6.0f, z.mx.z + 0.7f};
        z.center = b.center;
        z.c = std::cos(b.yaw_rad);
        z.s = std::sin(b.yaw_rad);
        zones.push_back(z);
    }
    const auto& pos = *mesh->positions;
    std::vector<uint8_t> inside(pos.size(), 0u);
    parallel_for(0, pos.size(), 8192, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) {
            for (std::size_t k = 0; k < zones.size() && !inside[i]; ++k) {
                const Zone& z = zones[k];
                const Vec3f p = rotate_yaw(pos[i] - z.center, z.c, -z.s);
                if (p.x >= z.mn.x && p.x <= z.mx.x && p.y >= z.mn.y && p.y <= z.mx.y && p.z >= z.mn.z && p.z <= z.mx.z) inside[i] = static_cast<uint8_t>(std::min<std::size_t>(k + 1, 255));
            }
        }
    });
    auto idx = std::make_shared<std::vector<uint32_t>>();
    idx->reserve(mesh->indices->size());
    for (std::size_t t = 0; t + 2 < mesh->indices->size(); t += 3) {
        const uint32_t a = (*mesh->indices)[t], b = (*mesh->indices)[t + 1], c = (*mesh->indices)[t + 2];
        // Every corner inside one zone. A neighbour sharing the party wall has corners beyond it.
        if (inside[a] && inside[a] == inside[b] && inside[a] == inside[c]) continue;
        idx->insert(idx->end(), {a, b, c});
    }
    auto out = std::make_shared<PolyMesh>(*mesh);
    out->indices = std::move(idx);
    return out;
}

// Appends a scene to an earlier one. Both play from frame 0; the shorter one holds its last frame.
std::shared_ptr<DestructionScene> merge_scenes(const DestructionScene& a, const DestructionScene& b) {
    auto out = std::make_shared<DestructionScene>(a);
    const std::size_t na = a.pieces.size(), nb = b.pieces.size();
    const uint32_t events = static_cast<uint32_t>(a.events.size()), clusters = a.pieces.empty() ? 0u : 1u + std::max_element(a.pieces.begin(), a.pieces.end(), [](const auto& x, const auto& y) { return x.cluster_id < y.cluster_id; })->cluster_id;
    for (auto p : b.pieces) {
        p.id += static_cast<uint32_t>(na);
        p.event_index += events;
        p.cluster_id += clusters;
        out->pieces.push_back(std::move(p));
    }
    for (auto c : b.constraints) {
        c.piece_a += static_cast<uint32_t>(na);
        c.piece_b += static_cast<uint32_t>(na);
        out->constraints.push_back(c);
    }
    out->sim_frames = std::max(a.sim_frames, b.sim_frames);
    out->frame_transforms.assign(static_cast<std::size_t>(out->sim_frames) * (na + nb), {});
    for (uint32_t f = 0; f < out->sim_frames; ++f) {
        SimFrameTransform* row = out->frame_transforms.data() + static_cast<std::size_t>(f) * (na + nb);
        const std::size_t fa = std::min(f, std::max(1u, a.sim_frames) - 1u), fb = std::min(f, std::max(1u, b.sim_frames) - 1u);
        for (std::size_t i = 0; i < na; ++i) row[i] = a.frame_transforms[fa * na + i];
        for (std::size_t i = 0; i < nb; ++i) row[na + i] = b.frame_transforms[fb * nb + i];
    }
    out->debris_positions.insert(out->debris_positions.end(), b.debris_positions.begin(), b.debris_positions.end());
    out->events.insert(out->events.end(), b.events.begin(), b.events.end());
    out->destroyed_buildings.insert(out->destroyed_buildings.end(), b.destroyed_buildings.begin(), b.destroyed_buildings.end());
    out->impact_refracture_events += b.impact_refracture_events;
    out->interior_cut_triangles += b.interior_cut_triangles;
    out->rebar_bar_count += b.rebar_bar_count;
    out->used_cyphys = a.used_cyphys || b.used_cyphys;
    out->fracture_pattern = b.fracture_pattern;
    return out;
}

// Puts the pieces in the place of what they come from: the buildings are flagged as destroyed, their triangles leave an
// existing mesh, and earlier destructions stay.
void store_result(graph::OpResult& res, const std::vector<GeometryContainer>& inputs, const Targets& t, std::shared_ptr<DestructionScene> scene,
                  const std::shared_ptr<PolyMesh>& ruins) {
    res.output = inputs.empty() ? GeometryContainer{} : inputs[0];
    for (int32_t i : t.buildings) scene->destroyed_buildings.push_back(static_cast<uint32_t>(i));
    if (!t.buildings.empty()) {
        auto city = std::make_shared<CityLayout>(*inputs[0].city);
        for (int32_t i : t.buildings) city->buildings[static_cast<std::size_t>(i)].is_destroyed = true;
        res.output.city = std::move(city);
        res.output.mesh = merge_meshes(without_buildings(res.output.mesh, *inputs[0].city, t.buildings), ruins);
    } else if (t.mesh) {
        res.output.mesh = ruins;
    } else {
        res.output.mesh = merge_meshes(res.output.mesh, ruins);
    }
    scene->baked_ruins_mesh = ruins;
    if (res.output.destruction && !res.output.destruction->empty()) {
        scene->baked_ruins_mesh = merge_meshes(res.output.destruction->baked_ruins_mesh, ruins);
        const auto baked = scene->baked_ruins_mesh;
        scene = merge_scenes(*res.output.destruction, *scene);
        scene->baked_ruins_mesh = baked;
    }
    res.output.destruction = std::move(scene);
}

void write_metadata(GeometryContainer& out, const Assembly& a) {
    const Structure& s = a.structures.front();
    out.metadata["fracture_source"] = a.source;
    out.metadata["fracture_volume"] = a.volume;
    out.metadata["fracture_yaw_rad"] = std::to_string(s.yaw_rad);
    out.metadata["fracture_foundation_depth_m"] = std::to_string(s.foundation_depth);
    out.metadata["fracture_size_m"] = std::to_string(s.size.x) + " " + std::to_string(s.size.y) + " " + std::to_string(s.size.z);
    out.metadata["fracture_buildings"] = std::to_string(a.structures.size());
}

const std::vector<graph::ParamSpec>& structure_params() {
    static const std::vector<graph::ParamSpec> params{
        {"structure", "Structure", "Buildings only. real = their own walls, slabs, stairs, partitions and windows; shell = the hollow shell of their bounding box", std::string("real")},
        {"use_building_materials", "Building Materials", "1 = each element keeps its material (concrete, brick, wood, glass), 0 = `material` everywhere except windows and furniture", int64_t{1}},
        {"include_furniture", "Include Furniture", "1 = the furniture of the rooms is part of the structure", int64_t{1}},
    };
    return params;
}

template <class T> std::vector<T> concat(std::vector<T> a, const std::vector<T>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

std::string read_fracture_settings(const graph::NodeInstance& node, FractureSettings& cfg) {
    const std::string structure = graph::param_str(node, "structure", "real");
    if (structure != "real" && structure != "shell") return "unknown structure '" + structure + "' (expected real or shell)";
    cfg.material = graph::param_str(node, "material", "concrete");
    if (!is_known_material(cfg.material)) return "unknown material '" + cfg.material + "' (expected concrete, wood, glass or brick)";
    cfg.real_structure = structure == "real";
    cfg.own_materials = graph::param_i64(node, "use_building_materials", 1) != 0;
    cfg.include_furniture = graph::param_i64(node, "include_furniture", 1) != 0;
    cfg.interior_noise_m = graph::param_f64(node, "interior_noise_m", -1.0);
    cfg.rebar = graph::param_i64(node, "rebar_enabled", 1) != 0;
    return {};
}

} // namespace

void register_physics_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    registry.register_op({
        "physics.material_fracture",
        "Physics",
        "Breaks a structure into bonded pieces without simulating it: 3D Voronoi cells per material (concrete with rebar, wood splinters along the grain, radial glass, brick courses) with relief on the inner faces. A building is broken wall by wall and slab by slab and replaced by its pieces; a closed PolyMesh is cut exactly, an open one is replaced by its bounding box (see fracture_volume).",
        1,
        1,
        concat<ParamSpec>({
            {"seed", "Seed", "Fracture RNG seed", int64_t{7070}},
            {"building_index", "Building Index", "Target CityLayout building (0-based). -1 = standalone 12x12x10 m placeholder building at the origin, whatever the input", int64_t{0}},
            {"use_input_mesh", "Fracture Input PolyMesh", "1 = fracture the input PolyMesh, 0 = CityBuilding (or the PolyMesh when the input has no CityLayout)", int64_t{0}},
            {"material", "Material Pattern", "concrete, wood, glass, or brick", std::string("concrete")},
            {"piece_count", "Target Voronoi Pieces", "Approximate fractured shard count (8..240); a real building has more, since each element is at least one piece", int64_t{72}},
            {"interior_noise_m", "Interior Cut Relief (m)", "3D FBM displacement on interior fracture planes (0..2, -1 = material default)", -1.0},
            {"rebar_enabled", "Exposed Rebar (Concrete)", "1 = generate bent steel rebar on broken concrete cuts", int64_t{1}},
            {"explode_view_m", "Exploded View Offset (m)", "Radial shard separation for visual inspection (0 = assembled)", 0.0},
        }, structure_params()),
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            FractureSettings cfg;
            cfg.seed = static_cast<uint32_t>(param_i64(node, "seed", 7070));
            cfg.target_pieces = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "piece_count", 72), 8, 240));
            const float explode_m = static_cast<float>(std::clamp(param_f64(node, "explode_view_m", 0.0), 0.0, 20.0));
            res.error = read_fracture_settings(node, cfg);
            const Targets t = find_targets(inputs, param_i64(node, "building_index", 0), param_i64(node, "use_input_mesh", 0) != 0, 0.0f, 1);
            if (res.error.empty()) res.error = t.error;
            if (!res.error.empty()) {
                res.error = "physics.material_fracture: " + res.error;
                return res;
            }
            EventRequest center;
            Assembly a = build_assembly(t, inputs, cfg, {place_event(center, t.reference, cfg.real_structure, 1)});
            if (a.pieces.empty()) {
                res.error = "physics.material_fracture produced zero valid Voronoi cells";
                return res;
            }
            auto scene = std::make_shared<DestructionScene>();
            scene->sim_frames = 1;
            scene->fracture_pattern = get_material_palette(cfg.material).pattern_name;
            for (const auto& s : a.mesh_stats) {
                scene->interior_cut_triangles += s.interior_tris;
                scene->rebar_bar_count += s.rebar_bars;
            }
            for (auto& fp : a.pieces) {
                if (explode_m > 1e-4f) fp.final_pos = fp.initial_pos + normalize(fp.initial_pos - t.reference.center()) * explode_m;
                scene->frame_transforms.push_back({fp.final_pos, {}});
            }
            scene->pieces = std::move(a.pieces);
            scene->constraints = std::move(a.constraints);
            const auto mesh = bake_ruins(*scene, cfg.seed, "SeedxelFracture_" + cfg.material);
            const uint32_t interior = scene->interior_cut_triangles, bars = scene->rebar_bar_count;
            const std::size_t pieces = scene->pieces.size();
            store_result(res, inputs, t, std::move(scene), mesh);
            res.output.metadata["fracture_pattern"] = get_material_palette(cfg.material).pattern_name;
            res.output.metadata["fracture_pieces"] = std::to_string(pieces);
            res.output.metadata["fracture_interior_tris"] = std::to_string(interior);
            res.output.metadata["fracture_rebar_bars"] = std::to_string(bars);
            write_metadata(res.output, a);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    registry.register_op({
        "physics.fracture_and_destroy",
        "Physics",
        "Destroys buildings, a PolyMesh or a placeholder at 60 Hz and records every frame (frame 0 is the rest pose). Events (blast, impact, collapse of a storey, earthquake, fire, flood) act at their own time and break the bonds between pieces; the weight of what stands is passed down through the remaining bonds, and overloaded ones fail in turn. Loose pieces fall on the terrain, collide (CyPhys; metadata used_cyphys=false means pieces only meet the ground) and split on hard impacts. The buildings are replaced by their pieces in the CityLayout and in an existing city mesh; chained nodes add up.",
        1,
        1,
        concat<ParamSpec>({
            {"seed", "Seed", "Fracture & debris RNG seed", int64_t{5050}},
            {"building_index", "Target Building Index", "Building index from CityLayout (0-based). -1 = standalone 12x12x10 m placeholder building at the origin, whatever the input", int64_t{0}},
            {"use_input_mesh", "Use Input PolyMesh", "1 = destroy the input PolyMesh", int64_t{0}},
            {"subdiv_x", "Fracture Density X", "Controls target Voronoi piece count", int64_t{5}},
            {"subdiv_y", "Fracture Density Y", "Controls target Voronoi piece count", int64_t{5}},
            {"subdiv_z", "Fracture Density Z", "Controls target Voronoi piece count", int64_t{4}},
            {"event_kind", "Event", "Main event: blast, impact, collapse, earthquake, fire, flood, or none (only `events`)", std::string("blast")},
            {"impact_mode", "Impact Point", "auto = upper corner of the facade; relative = impact_x/y/z are fractions of the target box (0..1: width, height, depth towards the street); world = metres", std::string("auto")},
            {"impact_x", "Impact X", "See impact_mode", 0.5},
            {"impact_y", "Impact Y", "See impact_mode", 0.5},
            {"impact_z", "Impact Z", "See impact_mode", 1.0},
            {"blast_force", "Blast Impulse (N*s)", "Impulse of a blast or an impact", 180000.0},
            {"blast_radius_m", "Event Radius (m)", "0 = automatic: for a blast 45% of the bounding diagonal and at least 6 m (shells and meshes: 85%, at least 9 m)", 0.0},
            {"event_magnitude", "Event Magnitude", "Earthquake: peak ground acceleration in g (0.6); flood: water depth in m (2.5); fire: intensity (1). 0 = the default in brackets", 0.0},
            {"event_time_s", "Event Time (s)", "Start of the main event", 0.0},
            {"events", "More Events (JSON)", "Array such as [{\"kind\":\"blast\",\"relative\":[0.5,0.1,1],\"radius_m\":8,\"magnitude\":2e5,\"time_s\":0.5}]. Keys: kind, position (world) or relative (0..1), direction, radius_m, magnitude, time_s", std::string("")},
            {"neighbour_radius_m", "Neighbour Radius (m)", "Also break the buildings whose centre is this close to the target (0 = the target only)", 0.0},
            {"max_buildings", "Max Buildings", "Upper bound of simulated buildings (1..24)", int64_t{6}},
            {"glue_strength_n", "Glue Strength (N)", "Bond strength against blasts and impacts", 45000.0},
            {"progressive_collapse", "Progressive Collapse", "1 = bonds overloaded by the weight they inherit fail in turn", int64_t{1}},
            {"safety_factor", "Safety Factor", "Load margin of the undamaged structure (1.1..20); lower collapses more easily", 2.5},
            {"sim_frames", "Simulation Frames", "Number of 60Hz frames in the cache (frame 0 = rest pose)", int64_t{90}},
            {"material", "Material Pattern", "concrete, brick, wood, or glass", std::string("concrete")},
            {"interior_noise_m", "Interior Cut Relief (m)", "3D FBM displacement on interior cuts (0..2, -1 = material default)", -1.0},
            {"rebar_enabled", "Exposed Steel Rebar", "1 = bent rebar on broken concrete chunks", int64_t{1}},
            {"enable_impact_refracture", "Dynamic Impact Re-Fracture", "1 = shatter falling chunks dynamically upon hard ground/body impact", int64_t{1}},
            {"impact_refracture_dv", "Re-Fracture Delta-V (m/s)", "Impact velocity shock threshold triggering secondary shattering", 2.8},
            {"max_refractures", "Max Re-Fractures", "Upper bound of secondary splits (0..1000); the refused ones are counted in refractures_refused", int64_t{64}},
            {"fire_spread_mps", "Fire Spread (m/s)", "Speed of the fire front, accelerated to fit the simulated time", 1.5},
        }, structure_params()),
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            FractureSettings cfg;
            SimulationSettings sim;
            cfg.seed = sim.seed = static_cast<uint32_t>(param_i64(node, "seed", 5050));
            auto density = [&](const char* name, int64_t d) { return static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, name, d), 2, 16)); };
            const uint32_t nx = density("subdiv_x", 5), ny = density("subdiv_y", 5), nz = density("subdiv_z", 4);
            cfg.target_pieces = std::clamp<uint32_t>(2u * (nx * ny + nz * ny) + nx * nz, 48u, 180u);
            cfg.glue_strength_n = static_cast<float>(std::clamp(param_f64(node, "glue_strength_n", 45000.0), 100.0, 1.0e9));
            sim.frames = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_frames", 90), 1, 1800));
            sim.refracture = param_i64(node, "enable_impact_refracture", 1) != 0;
            sim.refracture_dv = static_cast<float>(std::clamp(param_f64(node, "impact_refracture_dv", 2.8), 0.5, 40.0));
            sim.max_refractures = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "max_refractures", 64), 0, 1000));
            sim.progressive_collapse = param_i64(node, "progressive_collapse", 1) != 0;
            sim.safety_factor = static_cast<float>(std::clamp(param_f64(node, "safety_factor", 2.5), 1.1, 20.0));
            sim.fire_spread_mps = static_cast<float>(std::clamp(param_f64(node, "fire_spread_mps", 1.5), 0.0, 100.0));

            auto fail = [&](const std::string& why) {
                res.error = "physics.fracture_and_destroy: " + why;
                return res;
            };
            if (const std::string err = read_fracture_settings(node, cfg); !err.empty()) return fail(err);
            sim.rebar = cfg.rebar;
            sim.interior_noise_m = cfg.interior_noise_m;

            std::vector<EventRequest> requests;
            const std::string kind = param_str(node, "event_kind", "blast"), mode = param_str(node, "impact_mode", "auto");
            if (kind != "none" && !is_event_kind(kind)) return fail("unknown event_kind '" + kind + "' (expected " + kEventKinds + ", or none)");
            if (mode != "auto" && mode != "relative" && mode != "world") return fail("unknown impact_mode '" + mode + "' (expected auto, relative or world)");
            if (kind != "none") {
                EventRequest r;
                r.event.kind = kind;
                r.relative = mode != "world";
                if (mode != "auto") {
                    r.at = {static_cast<float>(param_f64(node, "impact_x", 0.5)), static_cast<float>(param_f64(node, "impact_y", 0.5)), static_cast<float>(param_f64(node, "impact_z", 1.0))};
                } else if (kind == "collapse") {
                    r.at = {0.5f, 0.12f, 0.8f};
                } else if (kind == "fire") {
                    r.at = {0.5f, 0.2f, 0.5f};
                } else if (kind == "flood") {
                    r.at = {0.5f, 0.0f, 3.0f};
                }
                if (!std::isfinite(r.at.x) || !std::isfinite(r.at.y) || !std::isfinite(r.at.z)) return fail("the impact point is not finite");
                const double radius = param_f64(node, "blast_radius_m", 0.0);
                r.event.radius_m = radius > 0.0 && std::isfinite(radius) ? static_cast<float>(std::clamp(radius, 0.5, 5000.0)) : 0.0f;
                r.event.magnitude = kind == "blast" || kind == "impact"
                    ? static_cast<float>(std::clamp(param_f64(node, "blast_force", 180000.0), 1e-3, 1.0e9))
                    : static_cast<float>(std::clamp(param_f64(node, "event_magnitude", 0.0), 0.0, 100.0));
                r.time_s = static_cast<float>(std::clamp(param_f64(node, "event_time_s", 0.0), 0.0, 600.0));
                requests.push_back(r);
            }
            if (const std::string err = parse_events(param_str(node, "events", ""), requests); !err.empty()) return fail(err);

            const Targets t = find_targets(inputs, param_i64(node, "building_index", 0), param_i64(node, "use_input_mesh", 0) != 0,
                                           static_cast<float>(std::clamp(param_f64(node, "neighbour_radius_m", 0.0), 0.0, 1000.0)),
                                           static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_buildings", 6), 1, 24)));
            if (!t.error.empty()) return fail(t.error);
            const bool real = cfg.real_structure && !t.buildings.empty();
            std::vector<DestructionEvent> events;
            for (const auto& r : requests) events.push_back(place_event(r, t.reference, real, sim.frames));

            Ground ground;
            std::string ground_err;
            if (!resolve_ground(inputs.empty() ? nullptr : &inputs[0], ctx, t.reference.base_center.y, ground, &res.pcie_download_bytes, &ground_err)) return fail(ground_err);
            if (t.buildings.empty()) ground = Ground{nullptr, nullptr, t.reference.base_center.y};

            Assembly a = build_assembly(t, inputs, cfg, events);
            if (a.pieces.empty()) return fail("no fractured pieces were produced");
            Assembly info;
            info.structures = a.structures;
            info.source = a.source;
            info.volume = a.volume;
            SimulationReport rep = simulate(std::move(a), events, ground, sim);
            const DestructionScene& s = *rep.scene;
            rep.scene->fracture_pattern = get_material_palette(cfg.material).pattern_name;
            auto& meta = res.output.metadata;
            const auto ruins = bake_ruins(s, cfg.seed, "SeedxelRuins_" + cfg.material);
            std::size_t loose = 0;
            float top = 0.0f;
            for (const auto& p : s.pieces) {
                const Vec3f d = p.final_pos - p.initial_pos;
                if (dot3(d, d) > 0.01f) ++loose;
                if (!p.is_static_anchor) top = std::max(top, p.final_pos.y - t.reference.base_center.y);
            }
            const std::size_t pieces = s.pieces.size(), broken = s.broken_constraint_count(), bonds = s.constraints.size();
            const uint32_t splits = s.impact_refracture_events, interior = s.interior_cut_triangles, bars = s.rebar_bar_count;
            const bool cyphys = s.used_cyphys;
            store_result(res, inputs, t, rep.scene, ruins);
            meta["fracture_pattern"] = get_material_palette(cfg.material).pattern_name;
            meta["fracture_pieces"] = std::to_string(pieces);
            meta["fracture_bonds"] = std::to_string(bonds);
            meta["broken_bonds"] = std::to_string(broken);
            meta["loose_pieces"] = std::to_string(loose);
            meta["remaining_height_m"] = std::to_string(top);
            meta["released_by_events"] = std::to_string(rep.released_by_blast);
            meta["released_by_overload"] = std::to_string(rep.released_by_overload);
            meta["burnt_pieces"] = std::to_string(rep.burnt_pieces);
            meta["impact_refracture_events"] = std::to_string(splits);
            meta["refractures_refused"] = std::to_string(rep.refractures_refused);
            meta["interior_cut_triangles"] = std::to_string(interior);
            meta["rebar_bar_count"] = std::to_string(bars);
            meta["used_cyphys"] = cyphys ? "true" : "false";
            meta["destruction_solver"] = cyphys ? "cyphys_convex_hulls" : "fallback_ground_only";
            meta["destruction_events"] = std::to_string(events.size());
            meta["destruction_ground"] = ground.has_field() ? "heightfield" : "plane";
            if (!events.empty()) meta["blast_radius_used_m"] = std::to_string(events[0].radius_m);
            write_metadata(res.output, info);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // ========================================================================
    // 3. physics.export_destruction_anim (Animated OpenUSD TimeSamples + UE5 VAT)
    // ========================================================================
    registry.register_op({
        "physics.export_destruction_anim",
        "Physics",
        "Exports a DestructionScene multi-frame cache as Animated OpenUSD (.usda TimeSamples at 60 FPS) AND a UE5 Rigid-Body VAT Pack (pos.png + rot.png + Chaos convex hulls JSON + multi-material rest.glb).",
        1,
        1,
        {
            {"output_prefix", "Output File Prefix", "Base path prefix without extension (writes .usda + _vat_*)", std::string("seedxel_destruction")},
            {"export_usda", "Export Animated USD", "1 = write <prefix>_anim.usda with per-frame TimeSamples", int64_t{1}},
            {"export_vat", "Export UE5 VAT Pack", "1 = write _vat_pos.png, _vat_rot.png, _vat_meta.json, _rest.glb", int64_t{1}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].destruction || inputs[0].destruction->empty()) {
                res.error = "physics.export_destruction_anim requires a DestructionScene on input 0";
                return res;
            }
            const auto& ds = *inputs[0].destruction;
            const std::string prefix = param_str(node, "output_prefix", "seedxel_destruction");
            const bool do_usda = (param_i64(node, "export_usda", 1) != 0);
            const bool do_vat = (param_i64(node, "export_vat", 1) != 0);

            res.output = inputs[0];
            std::string err;
            if (do_usda) {
                const std::string usda_path = prefix + "_anim.usda";
                if (!io::write_destruction_animated_usda(usda_path, ds, &err)) {
                    res.error = "Animated USD export failed: " + err;
                    return res;
                }
                res.output.metadata["exported_anim_usda"] = usda_path;
                res.written_files.push_back(usda_path);
            }
            if (do_vat) {
                io::VatExportResult vat_res;
                if (!io::write_destruction_vat_pack(prefix, ds, &vat_res, &err)) {
                    res.error = "UE5 VAT pack export failed: " + err;
                    return res;
                }
                res.output.metadata["exported_vat_pos"] = vat_res.pos_texture_path;
                res.output.metadata["exported_vat_rot"] = vat_res.rot_texture_path;
                res.output.metadata["exported_vat_meta"] = vat_res.metadata_json_path;
                res.output.metadata["exported_vat_rest_glb"] = vat_res.rest_glb_path;
                for (const auto& path : {vat_res.pos_texture_path, vat_res.rot_texture_path, vat_res.metadata_json_path, vat_res.rest_glb_path}) res.written_files.push_back(path);
            }
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // ========================================================================
    // 4. physics.drop_to_ground (Physically settle scattered props onto the terrain)
    // ========================================================================
    registry.register_op({
        "physics.drop_to_ground",
        "Physics",
        "Settles every point of the PointCloud onto the terrain. The first max_sim_bodies points are dropped from drop_height_m as rigid boxes of half-size prop_radius_m and collide with the heightfield and with each other (CyPhys; without it they settle vertically); all remaining points, and bodies still moving when sim_steps runs out, are snapped to the bilinearly sampled terrain height. Without a heightfield the ground is the plane y = 0. The rest orientation is written to the point attributes rot_x_rad, rot_y_rad and rot_z_rad (applied in that order) and counts to the physics_* metadata.",
        1,
        1,
        {
            {"drop_height_m", "Drop Height (m)", "Initial lift above terrain before physical drop", 3.5},
            {"sim_steps", "Sim Steps (60 Hz)", "Step budget; the simulation stops earlier once every body is at rest (a 3.5 m drop needs about 1 s of fall plus settling)", int64_t{240}},
            {"prop_radius_m", "Prop Radius (m)", "Collision half-size of each settled object", 0.45},
            {"max_sim_bodies", "Max Simulated Bodies", "Points simulated as rigid bodies (0..4096, in point order); the others are snapped to the terrain", int64_t{256}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].points || inputs[0].points->count() == 0) {
                res.error = "physics.drop_to_ground requires a non-empty PointCloud on input 0";
                return res;
            }
            const auto& in_pts = *inputs[0].points;
            const float lift = static_cast<float>(std::clamp(param_f64(node, "drop_height_m", 3.5), 0.1, 50.0));
            const uint32_t steps = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_steps", 240), 10, 600));
            const float rad = static_cast<float>(std::clamp(param_f64(node, "prop_radius_m", 0.45), 0.05, 5.0));
            const std::size_t max_bodies = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_sim_bodies", 256), 0, 4096));

            Ground ground;
            std::string ground_err;
            if (!resolve_ground(&inputs[0], ctx, 0.0f, ground, &res.pcie_download_bytes, &ground_err)) {
                res.error = "physics.drop_to_ground " + ground_err;
                return res;
            }
            const bool has_ground = ground.has_field();
            auto sample_ground = [&](float wx, float wz) { return ground.sample(wx, wz); };
            auto is_finite_pt = [](const Vec3f& p) {
                return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
            };

            auto out_pos = std::make_shared<std::vector<Vec3f>>(*in_pts.positions);
            const std::size_t n_pts = out_pos->size();
            const std::size_t sim_n = std::min(n_pts, max_bodies);
            std::size_t simulated = 0;  // Points that were actually dropped as bodies
            std::size_t unsettled = 0;  // Simulated points still moving at the end of the step budget (snapped)
            std::size_t skipped_non_finite = 0;
            uint32_t steps_run = 0;
            bool used_cyphys = false;

            auto rotations = std::make_shared<std::vector<Vec3f>>(n_pts); // Euler angles of the settled props
            float min_x = std::numeric_limits<float>::max(), max_x = -min_x, min_z = min_x, max_z = -min_x;
            for (std::size_t i = 0; i < sim_n; ++i) {
                const Vec3f& p = (*out_pos)[i];
                if (!is_finite_pt(p)) continue;
                min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
                min_z = std::min(min_z, p.z); max_z = std::max(max_z, p.z);
                ++simulated;
            }
            if (simulated > 0) {
                // Each prop is a box: unlike a sphere, which keeps rolling down any slope, it comes to rest by friction.
                // Without CyPhys the props settle without touching each other.
                RigidWorld world(ground, min_x, max_x, min_z, max_z, 4.0f + 4.0f * rad);
                used_cyphys = RigidWorld::has_contacts();
                std::vector<std::size_t> body(sim_n, 0u);
                std::vector<uint8_t> has_body(sim_n, 0u);
                for (std::size_t i = 0; i < sim_n; ++i) {
                    const Vec3f& p = (*out_pos)[i];
                    if (!is_finite_pt(p)) continue;
                    body[i] = world.add({nullptr, {rad, rad, rad}, 35.0f}, {p.x, sample_ground(p.x, p.z) + rad + lift, p.z}, true);
                    has_body[i] = 1u;
                }
                auto is_calm = [&](std::size_t i) {
                    if (world.sleeping(body[i])) return true;
                    const Vec3f v = world.state(body[i]).vel;
                    return dot3(v, v) <= 0.0225f;
                };
                // At rest: asleep, or slower than 15 cm/s for 12 steps in a row.
                uint32_t calm_steps = 0;
                for (uint32_t s = 0; s < steps && calm_steps < 12u; ++s) {
                    world.step(1.0f / 60.0f);
                    ++steps_run;
                    bool all_calm = true;
                    for (std::size_t i = 0; i < sim_n && all_calm; ++i) all_calm = !has_body[i] || is_calm(i);
                    calm_steps = all_calm ? calm_steps + 1u : 0u;
                }
                for (std::size_t i = 0; i < sim_n; ++i) {
                    if (!has_body[i]) continue;
                    const RigidState st = world.state(body[i]);
                    if (!is_finite_pt(st.pos)) {
                        (*out_pos)[i].y = sample_ground((*out_pos)[i].x, (*out_pos)[i].z);
                        ++unsettled;
                        continue;
                    }
                    const float g = sample_ground(st.pos.x, st.pos.z);
                    (*rotations)[i] = st.rot;
                    if (is_calm(i)) {
                        // On the terrain, or on top of another prop.
                        const float base = st.pos.y - rad;
                        (*out_pos)[i] = {st.pos.x, base - g <= rad ? g : base, st.pos.z};
                    } else {
                        // Still moving when the budget ran out: do not leave it in mid-air.
                        (*out_pos)[i] = {st.pos.x, g, st.pos.z};
                        ++unsettled;
                    }
                }
            }

            // Every point beyond the simulated ones is snapped to the same ground. Non-finite points are left
            // untouched and counted.
            for (std::size_t i = 0; i < n_pts; ++i) {
                Vec3f& p = (*out_pos)[i];
                if (!is_finite_pt(p)) { ++skipped_non_finite; continue; }
                if (i >= sim_n) p.y = sample_ground(p.x, p.z);
            }
            const std::size_t settled = simulated - unsettled;

            auto pts = std::make_shared<PointCloud>(in_pts);
            pts->positions = out_pos;
            for (int axis = 0; axis < 3; ++axis) {
                auto column = std::make_shared<std::vector<float>>(n_pts);
                for (std::size_t i = 0; i < n_pts; ++i) (*column)[i] = axis_get((*rotations)[i], axis);
                pts->float_attrs[axis == 0 ? "rot_x_rad" : (axis == 1 ? "rot_y_rad" : "rot_z_rad")] = std::move(column);
            }
            res.output = inputs[0];
            res.output.points = std::move(pts);
            res.output.metadata["physics_total_points"] = std::to_string(n_pts);
            res.output.metadata["physics_simulated_points"] = std::to_string(simulated);
            res.output.metadata["physics_settled_points"] = std::to_string(settled);
            res.output.metadata["physics_snapped_points"] = std::to_string(n_pts - skipped_non_finite - settled);
            res.output.metadata["physics_unsettled_points"] = std::to_string(unsettled);
            res.output.metadata["physics_max_sim_bodies"] = std::to_string(max_bodies);
            res.output.metadata["physics_non_finite_points"] = std::to_string(skipped_non_finite);
            res.output.metadata["physics_sim_steps_run"] = std::to_string(steps_run);
            res.output.metadata["physics_ground"] = has_ground ? "heightfield_bilinear" : "plane_y0";
            res.output.metadata["used_cyphys"] = used_cyphys ? "true" : "false";
            res.output.metadata["drop_to_ground_cyphys"] = used_cyphys ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });

    register_aftermath_operators(registry);
}

} // namespace sx::ops
