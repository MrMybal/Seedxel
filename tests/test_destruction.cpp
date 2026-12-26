#include "test_support.hpp"

#include "sx/core/city.hpp"
#include "sx/core/geometry.hpp"
#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/process.hpp"
#include "sx/core/world.hpp"
#include "sx/mcp/session.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <tuple>

using namespace sx;
using sx::test::require;

namespace {

using Params = std::vector<std::pair<std::string, graph::ParamValue>>;

// An operator that outputs a fixed container, to feed the destruction operators known inputs.
graph::OperatorRegistry registry_with_source(const GeometryContainer& geo) {
    mcp::Session session;
    graph::OperatorRegistry registry = session.registry();
    graph::OperatorDef def;
    def.type = "test.source";
    def.input_count = 0;
    def.output_count = 1;
    def.execute = [geo](const graph::NodeInstance&, const std::vector<GeometryContainer>&, const graph::EvalContext&) {
        graph::OpResult r;
        r.ok = true;
        r.output = geo;
        return r;
    };
    registry.register_op(def);
    return registry;
}

struct Bench {
    graph::OperatorRegistry registry;
    graph::Graph net;
    graph::NodeId last = 0;
    explicit Bench(const GeometryContainer& geo) : registry(registry_with_source(geo)) { last = net.add_node("test.source", registry); }
    GeometryContainer run(const std::string& type, const Params& params) {
        const auto id = net.add_node(type, registry);
        for (const auto& [k, v] : params) require(net.set_param(id, k, v), "unknown parameter " + k);
        require(net.connect(last, 0, id, 0), "connection refused");
        const auto rep = net.cook(id, registry, {});
        require(rep.ok, type + ": " + rep.error);
        last = id;
        return rep.output;
    }
    std::string error(const std::string& type, const Params& params) {
        const auto id = net.add_node(type, registry);
        for (const auto& [k, v] : params) require(net.set_param(id, k, v), "unknown parameter " + k);
        net.connect(last, 0, id, 0);
        const auto rep = net.cook(id, registry, {});
        net.remove_node(id);
        return rep.ok ? "" : rep.error;
    }
};

double num(const GeometryContainer& g, const std::string& key) { return std::stod(g.metadata.at(key)); }

BuildingSpec make_building(Vec3f center, float yaw, uint32_t floors) {
    BuildingSpec b;
    b.center = center;
    b.yaw_rad = yaw;
    b.width_m = 12.0f;
    b.depth_m = 9.0f;
    b.floors = floors;
    b.floor_height_m = 3.0f;
    b.foundation_depth_m = 1.0f;
    b.facade_material = "brick";
    auto put = [&](const char* id, Vec3f local, float dyaw, Vec3f scale, uint32_t floor) {
        ModularPlacement p;
        p.piece_id = id;
        p.world_pos = b.local_to_world(local);
        p.yaw_rad = yaw + dyaw;
        p.scale = scale;
        p.floor_index = floor;
        b.placements.push_back(p);
    };
    const float half_pi = 1.5707963f;
    for (uint32_t f = 0; f < floors; ++f) {
        const float y = 3.0f * static_cast<float>(f);
        put("floor_slab", {0, y, 0}, 0, {12.0f, 0.25f, 9.0f}, f);
        for (int k = 0; k < 4; ++k) {
            const float x = -4.5f + 3.0f * static_cast<float>(k);
            put(f == 0 && k == 1 ? "wall_door" : "wall_window", {x, y, 4.35f}, 0, {3.0f, 3.0f, 0.3f}, f);
            put("wall_window", {x, y, -4.35f}, 0, {3.0f, 3.0f, 0.3f}, f);
        }
        for (int k = 0; k < 3; ++k) {
            const float z = -3.0f + 3.0f * static_cast<float>(k);
            put("wall_solid", {5.85f, y, z}, half_pi, {3.0f, 3.0f, 0.3f}, f);
            put("wall_solid", {-5.85f, y, z}, half_pi, {3.0f, 3.0f, 0.3f}, f);
        }
        put("interior_partition", {0, y + 0.25f, 0}, half_pi, {8.6f, 2.7f, 0.15f}, f);
    }
    put("roof_slab", {0, 3.0f * static_cast<float>(floors), 0}, 0, {12.0f, 0.3f, 9.0f}, floors);
    return b;
}

GeometryContainer make_world(uint32_t floors, float slope, int buildings = 1) {
    GeometryContainer g;
    auto hf = std::make_shared<Heightfield>();
    hf->width = hf->height = 129;
    hf->world_size_x = hf->world_size_z = 256.0f;
    std::vector<float> h(129u * 129u);
    for (int z = 0; z < 129; ++z) for (int x = 0; x < 129; ++x) h[static_cast<std::size_t>(z * 129 + x)] = slope * (2.0f * static_cast<float>(x) - 128.0f);
    hf->set_layer("height", std::move(h));
    g.heightfield = hf;
    auto city = std::make_shared<CityLayout>();
    for (int i = 0; i < buildings; ++i) {
        auto b = make_building({128.0f, 0.0f, 128.0f + 16.0f * static_cast<float>(i)}, 0.4f, floors);
        b.id = static_cast<uint32_t>(i);
        city->buildings.push_back(b);
    }
    g.city = city;
    return g;
}

const DestructionScene& scene_of(const GeometryContainer& g) {
    require(g.destruction && !g.destruction->empty(), "no DestructionScene");
    const auto& d = *g.destruction;
    require(d.frame_transforms.size() == d.pieces.size() * d.sim_frames, "frame cache size mismatch");
    for (const auto& t : d.frame_transforms) require(std::isfinite(t.pos.x + t.pos.y + t.pos.z + t.rot_rad.x + t.rot_rad.y + t.rot_rad.z), "non-finite frame");
    return d;
}

void undamaged_building_stands() {
    Bench b(make_world(4, 0.0f));
    const auto g = b.run("physics.fracture_and_destroy", {{"event_kind", std::string("none")}, {"sim_frames", int64_t{40}}});
    require(num(g, "broken_bonds") == 0 && num(g, "loose_pieces") == 0, "a building without damage collapsed: " + g.metadata.at("broken_bonds") + " bonds");
    Bench m(make_world(4, 0.0f));
    const auto broken = m.run("physics.material_fracture", {});
    const auto& d = scene_of(broken);
    std::map<std::string, int> kinds;
    for (const auto& p : d.pieces) ++kinds[p.material];
    require(kinds["brick"] > 20 && kinds["glass"] > 10 && kinds["concrete"] >= 5, "the pieces do not follow the materials of the building");
}

void building_is_replaced_and_destructions_add_up() {
    Bench b(make_world(3, 0.0f, 3));
    const auto g1 = b.run("physics.fracture_and_destroy", {{"building_index", int64_t{0}}, {"sim_frames", int64_t{30}}});
    require(g1.city->buildings[0].is_destroyed && !g1.city->buildings[1].is_destroyed, "wrong building flagged");
    const std::size_t p1 = scene_of(g1).pieces.size(), t1 = g1.mesh->triangle_count();
    require(!b.error("physics.fracture_and_destroy", {{"building_index", int64_t{0}}}).empty(), "a destroyed building was destroyed again");
    const auto g2 = b.run("physics.fracture_and_destroy", {{"building_index", int64_t{2}}, {"sim_frames", int64_t{50}}});
    const auto& d2 = scene_of(g2);
    require(g2.city->buildings[0].is_destroyed && g2.city->buildings[2].is_destroyed && !g2.city->buildings[1].is_destroyed, "flags lost");
    require(d2.pieces.size() > p1 && d2.sim_frames == 50 && g2.mesh->triangle_count() > t1, "the second destruction replaced the first one");
    require(d2.destroyed_buildings == std::vector<uint32_t>({0u, 2u}), "destroyed building list is wrong");
    for (const auto& c : d2.constraints) require(d2.pieces[c.piece_a].building_index == d2.pieces[c.piece_b].building_index, "a bond links two buildings");
}

void rubble_rests_on_the_terrain() {
    Bench b(make_world(4, 0.12f));
    const auto g = b.run("physics.fracture_and_destroy", {{"blast_force", 900000.0}, {"sim_frames", int64_t{240}}});
    const auto& d = scene_of(g);
    int fallen = 0, wrong = 0;
    for (const auto& p : d.pieces) {
        const Vec3f m = p.final_pos - p.initial_pos;
        if (p.is_static_anchor || m.y > -1.0f || !p.is_sleeping) continue;
        ++fallen;
        const float ground = 0.12f * (p.final_pos.x - 128.0f);
        if (p.final_pos.y < ground - 0.6f || p.final_pos.y > std::max(ground, 0.3f) + 7.0f) ++wrong;
    }
    require(fallen > 20, "too few pieces fell: " + std::to_string(fallen));
    require(wrong * 25 <= fallen, std::to_string(wrong) + " of " + std::to_string(fallen) + " pieces are not on the terrain");
    require(g.metadata.at("destruction_ground") == "heightfield", "the terrain was ignored");
}

void collapse_progresses_through_the_building() {
    Bench a(make_world(8, 0.0f)), b(make_world(8, 0.0f));
    const Params common{{"event_kind", std::string("collapse")}, {"blast_radius_m", 6.0}, {"impact_mode", std::string("relative")},
                        {"impact_x", 0.5}, {"impact_y", 0.06}, {"impact_z", 0.9}, {"sim_frames", int64_t{180}}};
    Params off = common;
    off.push_back({"progressive_collapse", int64_t{0}});
    const auto with = a.run("physics.fracture_and_destroy", common), without = b.run("physics.fracture_and_destroy", off);
    require(num(with, "released_by_overload") > 8, "nothing failed under the redistributed load: " + with.metadata.at("released_by_overload") + " overload, " + with.metadata.at("released_by_events") + " events, " +
            with.metadata.at("loose_pieces") + "/" + with.metadata.at("fracture_pieces") + " loose, without: " + without.metadata.at("loose_pieces"));
    require(num(with, "loose_pieces") > 1.3 * num(without, "loose_pieces"), "progressive collapse changes nothing: " +
            with.metadata.at("loose_pieces") + " against " + without.metadata.at("loose_pieces"));
    std::map<int32_t, int> releases;
    for (const auto& p : scene_of(with).pieces) if (p.dynamic_release_frame > 1) ++releases[p.dynamic_release_frame];
    require(releases.size() >= 3, "the collapse happened all at once");
}

void events_act_at_their_place_and_time() {
    Bench b(make_world(6, 0.0f));
    const auto g = b.run("physics.fracture_and_destroy",
        {{"impact_mode", std::string("relative")}, {"impact_x", 0.05}, {"impact_y", 0.9}, {"impact_z", 1.0}, {"blast_radius_m", 6.0},
         {"blast_force", 400000.0}, {"progressive_collapse", int64_t{0}}, {"sim_frames", int64_t{90}},
         {"events", std::string(R"([{"kind":"blast","relative":[0.95,0.9,1.0],"radius_m":6,"magnitude":400000,"time_s":0.5}])")}});
    const auto& d = scene_of(g);
    require(d.events.size() == 2 && d.events[1].start_frame == 30, "event list is wrong");
    int early_near_second = 0, late = 0, early = 0;
    for (std::size_t i = 0; i < d.pieces.size(); ++i) {
        const Vec3f m = d.frame_transforms[30 * d.pieces.size() + i].pos - d.pieces[i].initial_pos;
        const bool moved = m.x * m.x + m.y * m.y + m.z * m.z > 0.01f;
        const Vec3f q = d.pieces[i].initial_pos - d.events[1].position;
        const bool second = q.x * q.x + q.y * q.y + q.z * q.z < 9.0f;
        early += moved;
        early_near_second += moved && second;
        const Vec3f e = d.pieces[i].final_pos - d.pieces[i].initial_pos;
        late += second && e.x * e.x + e.y * e.y + e.z * e.z > 0.01f;
    }
    require(early > 5 && early_near_second == 0 && late > 3, "events ignore their place or time: " + std::to_string(early) + " " + std::to_string(early_near_second) + " " + std::to_string(late));
}

void natural_disasters_scale_with_magnitude() {
    auto loose = [](const char* kind, double magnitude, int64_t frames) {
        Bench b(make_world(5, 0.0f));
        const auto g = b.run("physics.fracture_and_destroy", {{"event_kind", std::string(kind)}, {"event_magnitude", magnitude}, {"sim_frames", frames}});
        (void)scene_of(g);
        return std::pair<double, double>{num(g, "loose_pieces"), num(g, "burnt_pieces")};
    };
    const double weak = loose("earthquake", 0.05, 90).first, strong = loose("earthquake", 1.6, 150).first;
    require(weak <= 8 && strong > weak + 40, "earthquake: " + std::to_string(weak) + " then " + std::to_string(strong));
    const double low = loose("flood", 0.3, 120).first, high = loose("flood", 5.0, 120).first;
    require(high > low + 10, "flood: " + std::to_string(low) + " then " + std::to_string(high));
    require(loose("fire", 2.0, 300).second > 40, "the fire burnt nothing");
}

void refracture_limit_is_reported() {
    Bench b(make_world(4, 0.0f));
    const auto g = b.run("physics.fracture_and_destroy", {{"blast_force", 900000.0}, {"max_refractures", int64_t{2}}, {"sim_frames", int64_t{120}}});
    require(num(g, "impact_refracture_events") == 2 && num(g, "refractures_refused") > 0, "the limit is silent");
}

void invalid_requests_are_explained() {
    Bench b(make_world(2, 0.0f));
    const char* op = "physics.fracture_and_destroy";
    require(!b.error(op, {{"event_kind", std::string("tornado")}}).empty(), "unknown event accepted");
    require(!b.error(op, {{"events", std::string("[{\"radius\":3}]")}}).empty(), "unknown key accepted");
    require(!b.error(op, {{"events", std::string("{")}}).empty(), "broken JSON accepted");
    require(!b.error(op, {{"structure", std::string("x")}}).empty(), "unknown structure accepted");
}

double mesh_volume(const std::vector<Vec3f>& p, const std::vector<uint32_t>& idx) {
    double v = 0.0;
    for (std::size_t t = 0; t + 2 < idx.size(); t += 3) {
        const Vec3f &a = p[idx[t]], &b = p[idx[t + 1]], &c = p[idx[t + 2]];
        v += static_cast<double>(a.x * (b.y * c.z - b.z * c.y) + a.y * (b.z * c.x - b.x * c.z) + a.z * (b.x * c.y - b.y * c.x)) / 6.0;
    }
    return v;
}

// A square ring: concave, with a hole through it.
std::shared_ptr<PolyMesh> make_ring() {
    auto pos = std::make_shared<std::vector<Vec3f>>();
    auto idx = std::make_shared<std::vector<uint32_t>>();
    for (float y : {0.0f, 1.0f}) for (float r : {1.0f, 2.0f}) for (int k = 0; k < 4; ++k)
        pos->push_back({(k == 0 || k == 3) ? -r : r, y, k < 2 ? -r : r});
    auto quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) { idx->insert(idx->end(), {a, b, c, a, c, d}); };
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t n = (k + 1) % 4, i0 = k, i1 = n, o0 = 4 + k, o1 = 4 + n;
        quad(o0, o0 + 8, o1 + 8, o1);
        quad(i0, i1, i1 + 8, i0 + 8);
        quad(o0, o1, i1, i0);
        quad(o0 + 8, i0 + 8, i1 + 8, o1 + 8);
    }
    auto m = std::make_shared<PolyMesh>();
    m->positions = pos;
    m->indices = idx;
    return m;
}

void closed_mesh_is_cut_exactly() {
    GeometryContainer g;
    g.mesh = make_ring();
    const double whole = mesh_volume(*g.mesh->positions, *g.mesh->indices);
    require(std::abs(whole - 12.0) < 1e-3, "test mesh is wrong: " + std::to_string(whole));
    Bench b(g);
    const auto out = b.run("physics.material_fracture", {{"use_input_mesh", int64_t{1}}, {"piece_count", int64_t{40}}, {"rebar_enabled", int64_t{0}}});
    require(out.metadata.at("fracture_volume") == "exact_mesh_volume", "the bounding box was used");
    double sum = 0.0;
    for (const auto& p : scene_of(out).pieces) {
        sum += mesh_volume(p.local_positions, p.local_indices);
        for (const auto& v : p.local_positions) {
            const Vec3f w = v + p.initial_pos;
            require(std::max(std::abs(w.x), std::abs(w.z)) > 0.999f, "a piece fills the hole of the ring");
        }
    }
    require(std::abs(sum - whole) < 0.01 * whole, "volume " + std::to_string(sum) + " instead of " + std::to_string(whole));
}

void same_seed_same_result() {
    auto once = [] {
        Bench b(make_world(5, 0.05f));
        return b.run("physics.fracture_and_destroy", {{"blast_force", 600000.0}, {"sim_frames", int64_t{80}}});
    };
    const auto a = once(), b = once();
    const auto &fa = a.destruction->frame_transforms, &fb = b.destruction->frame_transforms;
    require(fa.size() == fb.size(), "different piece counts");
    for (std::size_t i = 0; i < fa.size(); ++i) require(fa[i].pos.x == fb[i].pos.x && fa[i].pos.y == fb[i].pos.y && fa[i].rot_rad.z == fb[i].rot_rad.z, "different frames");
}

std::string g_self;

// Bits of every pose of a destruction and of a drop of props that pile up on each other.
std::string physics_fingerprint() {
    uint64_t h = 14695981039346656037ull;
    const auto mix = [&h](const Vec3f& v) {
        for (const float f : {v.x, v.y, v.z}) h = (h ^ std::bit_cast<uint32_t>(f)) * 1099511628211ull;
    };
    Bench b(make_world(5, 0.05f, 3));
    const auto broken = b.run("physics.fracture_and_destroy", {{"blast_force", 900000.0}, {"neighbour_radius_m", 40.0}, {"sim_frames", int64_t{60}}});
    for (const auto& t : scene_of(broken).frame_transforms) { mix(t.pos); mix(t.rot_rad); }
    GeometryContainer g = make_world(1, 0.02f);
    g.city = nullptr;
    auto points = std::make_shared<PointCloud>();
    auto positions = std::make_shared<std::vector<Vec3f>>();
    for (int i = 0; i < 600; ++i) positions->push_back({100.0f + 0.6f * static_cast<float>(i % 25), 0.0f, 100.0f + 0.6f * static_cast<float>(i / 25)});
    points->positions = positions;
    g.points = points;
    const auto dropped = Bench(g).run("physics.drop_to_ground", {{"max_sim_bodies", int64_t{600}}});
    for (const auto& p : *dropped.points->positions) mix(p);
    return std::to_string(h);
}

void physics_does_not_depend_on_the_thread_count() {
    const std::string here = physics_fingerprint(), other = parallel_thread_count() == 1 ? "4" : "1";
#ifdef _WIN32
    _putenv_s("SEEDXEL_THREADS", other.c_str());
#else
    setenv("SEEDXEL_THREADS", other.c_str(), 1);
#endif
    const auto child = run_process(g_self, {"--fingerprint"}, std::chrono::seconds(120));
#ifdef _WIN32
    _putenv_s("SEEDXEL_THREADS", "");
#else
    unsetenv("SEEDXEL_THREADS");
#endif
    require(child.ok(), "the child process failed: " + child.error + child.output);
    require(child.output.find(here) != std::string::npos, here + " here, with " + other + " threads: " + child.output);
}

void storm_topples_trees_downwind() {
    GeometryContainer g;
    auto set = std::make_shared<InstanceSet>();
    InstancePrototype tree, rock;
    tree.category = "canopy_tree";
    rock.category = "rock";
    rock.stratum = 2;
    set->prototypes = {tree, rock};
    for (int i = 0; i < 400; ++i) {
        set->positions.push_back({static_cast<float>(i % 20) * 5.0f, 0.0f, static_cast<float>(i / 20) * 5.0f});
        set->prototype_ids.push_back(i % 4 == 0 ? 1u : 0u);
        set->scales.push_back(1.0f);
        set->yaw_radians.push_back(0.0f);
    }
    g.instances = set;
    auto fallen = [&](double wind) {
        Bench b(g);
        const auto out = b.run("physics.topple_trees", {{"wind_speed_mps", wind}, {"wind_direction_deg", 0.0}});
        int n = 0;
        for (std::size_t i = 0; i < 400; ++i) {
            const bool down = out.instances->tilts_rad[i].z != 0.0f;
            require(!down || i % 4 != 0, "a rock was toppled");
            require(!down || std::cos(out.instances->yaw_radians[i]) > 0.9f, "a tree fell against the wind");
            n += down;
        }
        return n;
    };
    const int breeze = fallen(8.0), storm = fallen(45.0);
    require(breeze == 0 && storm > 150, "storm felled " + std::to_string(storm) + ", breeze " + std::to_string(breeze));
}

void dust_rises_from_shocks_only() {
    const TemporaryDirectory dir("seedxel_dust_test");
    const auto g = GeometryContainer{};
    const auto run = [&](const Params& destroy, Params dust) {
        Bench b(g);
        b.run("physics.fracture_and_destroy", destroy);
        return b.run("physics.destruction_dust", dust);
    };
    const auto number = [](const GeometryContainer& o, const char* key) { return o.metadata.count(key) ? std::stoi(o.metadata.at(key)) : 0; };
    const std::string prefix = path_to_utf8(dir.path() / path_from_utf8("nuage_\xC3\xA9"));
    const auto collapse = run({{"event_kind", std::string("collapse")}, {"blast_radius_m", 12.0}, {"sim_frames", int64_t{120}}}, {{"output_prefix", prefix}, {"resolution", int64_t{32}}, {"linger_s", 0.5}});
    require(number(collapse, "dust_impacts") > 0 && number(collapse, "dust_sources") > 0 && number(collapse, "smoke_sources") == 0, "a collapse raised no dust, impacts: " + collapse.metadata.at("dust_impacts") + ", loose: " + collapse.metadata.at("loose_pieces"));
    const auto files = number(collapse, "dust_frames");
    require(files == 61, "expected 2.5 s at 24 FPS, got " + std::to_string(files));
    require(std::filesystem::exists(path_from_utf8(prefix + "_dust.json")) && std::filesystem::exists(path_from_utf8(prefix + "_dust_0060.png")), "missing exported volume");
    const auto quiet = run({{"event_kind", std::string("earthquake")}, {"event_magnitude", 0.001}, {"sim_frames", int64_t{60}}}, {});
    require(number(quiet, "dust_impacts") == 0 && number(quiet, "dust_sources") == 0, "dust without any shock");
    const auto fire = run({{"event_kind", std::string("fire")}, {"sim_frames", int64_t{60}}}, {});
    require(number(fire, "smoke_sources") == 1, "a fire without smoke");
}

} // namespace

int main(int argc, char** argv) {
    g_self = path_to_utf8(std::filesystem::absolute(argv[0]));
    if (argc > 1 && std::string(argv[1]) == "--fingerprint") {
        std::printf("%s\n", physics_fingerprint().c_str());
        return 0;
    }
    return sx::test::run_cases({
        {"undamaged_building_stands", undamaged_building_stands},
        {"building_is_replaced_and_destructions_add_up", building_is_replaced_and_destructions_add_up},
        {"rubble_rests_on_the_terrain", rubble_rests_on_the_terrain},
        {"collapse_progresses_through_the_building", collapse_progresses_through_the_building},
        {"events_act_at_their_place_and_time", events_act_at_their_place_and_time},
        {"natural_disasters_scale_with_magnitude", natural_disasters_scale_with_magnitude},
        {"refracture_limit_is_reported", refracture_limit_is_reported},
        {"invalid_requests_are_explained", invalid_requests_are_explained},
        {"closed_mesh_is_cut_exactly", closed_mesh_is_cut_exactly},
        {"same_seed_same_result", same_seed_same_result},
        {"physics_does_not_depend_on_the_thread_count", physics_does_not_depend_on_the_thread_count},
        {"storm_topples_trees_downwind", storm_topples_trees_downwind},
        {"dust_rises_from_shocks_only", dust_rises_from_shocks_only},
    }, argc, argv);
}
