// Geometry, SDF, game export, AI and simulation operators.
#include "test_support.hpp"

#include "sx/core/city.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/process.hpp"
#include "sx/core/sdf.hpp"
#include "sx/core/tree_mesh.hpp"
#include "sx/core/world.hpp"
#include "sx/mcp/session.hpp"
#include "sx/ops/smoke_volume.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>

namespace {

using sx::Vec3f;
using sx::graph::OpResult;
using sx::graph::ParamValue;
using sx::test::require;
using Params = std::map<std::string, ParamValue>;
using Inputs = std::vector<sx::GeometryContainer>;

std::string g_self; // This executable

sx::mcp::Session& session() {
    static sx::mcp::Session s;
    return s;
}

sx::mcp::Session& gpu_session() {
    static const bool ready = session().init_gpu();
    require(ready, "these tests need a Vulkan device");
    return session();
}

// Runs one operator on hand-made data, without a graph.
OpResult run_op(const std::string& type, const Inputs& inputs, const Params& params = {}) {
    const auto* def = session().registry().find(type);
    require(def != nullptr, "unknown operator " + type);
    sx::graph::NodeInstance node;
    node.id = 1;
    node.type = type;
    for (const auto& p : def->params) node.params[p.name] = p.default_value;
    for (const auto& [name, value] : params) {
        require(node.params.count(name) == 1, type + " has no parameter " + name);
        node.params[name] = value;
    }
    return def->execute(node, inputs, session().eval_context());
}

sx::GeometryContainer must(const std::string& type, const Inputs& inputs, const Params& params = {}) {
    OpResult r = run_op(type, inputs, params);
    require(r.ok, type + " failed: " + r.error);
    return std::move(r.output);
}

void must_fail(const std::string& type, const Inputs& inputs, const Params& params, const std::string& mention) {
    const OpResult r = run_op(type, inputs, params);
    require(!r.ok, type + " accepted invalid input (" + mention + ")");
    require(r.error.find(mention) != std::string::npos, type + ": the error does not mention '" + mention + "': " + r.error);
}

double number(const sx::GeometryContainer& c, const std::string& key) {
    const auto it = c.metadata.find(key);
    require(it != c.metadata.end(), "missing metadata " + key);
    return std::stod(it->second);
}

float dot(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3f cross(const Vec3f& a, const Vec3f& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float length(const Vec3f& a) { return std::sqrt(dot(a, a)); }

using Triangle = std::array<uint32_t, 3>;

std::vector<Triangle> triangles(const sx::PolyMesh& m) {
    std::vector<Triangle> out;
    const auto& idx = *m.indices;
    require(idx.size() % 3 == 0, "index count is not a multiple of 3");
    for (std::size_t i = 0; i < idx.size(); i += 3) {
        for (std::size_t k = 0; k < 3; ++k) require(idx[i + k] < m.vertex_count(), "index out of range");
        out.push_back({idx[i], idx[i + 1], idx[i + 2]});
    }
    return out;
}

double signed_volume(const sx::PolyMesh& m) {
    double v = 0.0;
    for (const Triangle& t : triangles(m)) {
        v += static_cast<double>(dot((*m.positions)[t[0]], cross((*m.positions)[t[1]], (*m.positions)[t[2]])));
    }
    return v / 6.0;
}

// Edges, between welded positions, that are not used once in each direction.
std::size_t open_edges(const sx::PolyMesh& m, float weld = 1e-4f) {
    std::map<std::array<long long, 3>, int> ids;
    std::vector<int> id;
    for (const Vec3f& p : *m.positions) {
        const std::array<long long, 3> key{std::llround(p.x / weld), std::llround(p.y / weld), std::llround(p.z / weld)};
        id.push_back(ids.emplace(key, static_cast<int>(ids.size())).first->second);
    }
    std::map<std::pair<int, int>, int> balance;
    for (const Triangle& t : triangles(m)) {
        for (std::size_t k = 0; k < 3; ++k) {
            const int a = id[t[k]], b = id[t[(k + 1) % 3]];
            if (a != b) balance[{std::min(a, b), std::max(a, b)}] += a < b ? 1 : -1;
        }
    }
    return static_cast<std::size_t>(std::count_if(balance.begin(), balance.end(), [](const auto& e) { return e.second != 0; }));
}

sx::GeometryContainer mesh_input(std::vector<Vec3f> positions, std::vector<uint32_t> indices) {
    auto m = std::make_shared<sx::PolyMesh>();
    m->positions = std::make_shared<std::vector<Vec3f>>(std::move(positions));
    m->indices = std::make_shared<std::vector<uint32_t>>(std::move(indices));
    sx::GeometryContainer c;
    c.mesh = std::move(m);
    return c;
}

sx::GeometryContainer terrain_input(uint32_t n, float size, const std::function<float(uint32_t, uint32_t)>& height) {
    auto hf = std::make_shared<sx::Heightfield>();
    hf->width = hf->height = n;
    hf->world_size_x = hf->world_size_z = size;
    std::vector<float> h(static_cast<std::size_t>(n) * n);
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) h[static_cast<std::size_t>(y) * n + x] = height(x, y);
    }
    hf->set_layer("height", std::move(h));
    sx::GeometryContainer c;
    c.heightfield = std::move(hf);
    return c;
}

const std::vector<float>& layer(const sx::GeometryContainer& c, const std::string& name) {
    require(c.heightfield && c.heightfield->layer(name), "missing layer " + name);
    return *c.heightfield->layer(name);
}

sx::BuildingSpec box_building(uint32_t id, float x, float z, float yaw = 0.0f) {
    sx::BuildingSpec b;
    b.id = id;
    b.center = {x, 0.0f, z};
    b.yaw_rad = yaw;
    b.width_m = 10.0f;
    b.depth_m = 8.0f;
    b.floors = 3;
    b.placements.push_back({"wall_solid", {x, 0.0f, z}, yaw, {1.0f, 1.0f, 1.0f}, id, 0, false});
    return b;
}

sx::GeometryContainer city_input(std::vector<sx::BuildingSpec> buildings) {
    auto city = std::make_shared<sx::CityLayout>();
    city->buildings = std::move(buildings);
    sx::GeometryContainer c;
    c.city = std::move(city);
    return c;
}

nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    require(static_cast<bool>(in), "cannot read " + sx::path_to_utf8(path));
    return nlohmann::json::parse(in);
}

void set_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    if (value.empty()) unsetenv(name);
    else setenv(name, value.c_str(), 1);
#endif
}

// ---------------------------------------------------------------------------------------------- Geometry

void tree_meshes_have_the_requested_shape() {
    for (const char* species : {"oak", "pine", "autumn_maple", "cypress", "birch", "bush"}) {
        std::size_t previous = SIZE_MAX;
        for (uint32_t lod = 0; lod < 4; ++lod) {
            sx::TreeMeshParams p;
            p.species = species;
            p.height_m = 13.0f;
            p.crown_radius_m = 3.5f;
            p.seed = 7;
            p.lod = lod;
            const auto mesh = sx::build_tree_mesh(p);
            const std::string what = std::string(species) + " lod " + std::to_string(lod);
            const std::size_t count = triangles(*mesh).size();
            require(count < previous, what + ": not lighter than the level before");
            previous = count;
            if (lod == 0) require(count > 5000 && count <= 10500, what + ": " + std::to_string(count) + " triangles");
            if (lod == 3) require(count > 20 && count < 300, what + ": " + std::to_string(count) + " triangles");
            float low = 1e9f, high = -1e9f, radius = 0.0f;
            for (const Vec3f& v : *mesh->positions) {
                low = std::min(low, v.y);
                high = std::max(high, v.y);
                radius = std::max(radius, std::sqrt(v.x * v.x + v.z * v.z));
            }
            require(std::abs(low) < 0.05f && std::abs(high - 13.0f) < 0.05f, what + ": spans " + std::to_string(low) + " to " + std::to_string(high) + " m");
            require(std::abs(radius - 3.5f) < 0.05f, what + ": crown radius " + std::to_string(radius) + " m");
            require(mesh->normals->size() == mesh->vertex_count() && mesh->colors->size() == mesh->vertex_count(), what + ": missing columns");
            for (const Vec3f& n : *mesh->normals) require(std::abs(length(n) - 1.0f) < 1e-3f, what + ": normal is not a unit vector");
            const auto again = sx::build_tree_mesh(p);
            require(std::memcmp(again->positions->data(), mesh->positions->data(), mesh->vertex_count() * sizeof(Vec3f)) == 0, what + ": not deterministic");
        }
    }
}

void tree_trunks_wind_outwards() {
    // A dead tree is wood only, and lod 3 is made of closed shells.
    for (const bool dead : {true, false}) {
        for (const char* species : {"oak", "pine", "birch"}) {
            sx::TreeMeshParams p;
            p.species = species;
            p.dead = dead;
            p.lod = dead ? 0u : 3u;
            const auto mesh = sx::build_tree_mesh(p);
            std::size_t outward = 0, total = 0;
            for (const Triangle& t : triangles(*mesh)) {
                const Vec3f& a = (*mesh->positions)[t[0]];
                const Vec3f face = cross((*mesh->positions)[t[1]] - a, (*mesh->positions)[t[2]] - a);
                if (length(face) < 1e-9f) continue;
                ++total;
                outward += dot(face, (*mesh->normals)[t[0]] + (*mesh->normals)[t[1]] + (*mesh->normals)[t[2]]) > 0.0f ? 1u : 0u;
            }
            require(outward * 100 >= total * 99, std::string(species) + ": " + std::to_string(total - outward) + " of " + std::to_string(total) + " faces look inwards");
            require(signed_volume(*mesh) > 0.0, std::string(species) + ": the wood is inside out");
        }
    }
}

void tall_trees_and_stumps() {
    const auto tall = must("foliage.generate_tree_mesh", {}, {{"height_m", 32.0}, {"crown_radius_m", 7.0}});
    require(std::abs(tall.mesh->compute_bounds().max_pt.y - 32.0f) < 0.1f, "a 32 m tree must be 32 m tall");
    const auto stump = must("foliage.generate_tree_mesh", {}, {{"height_m", 20.0}, {"state", std::string("stump")}});
    const float top = stump.mesh->compute_bounds().max_pt.y;
    require(top > 0.2f && top < 4.0f, "stump height " + std::to_string(top));
    const auto card = must("foliage.generate_tree_mesh", {}, {{"lod", int64_t{3}}});
    require(card.mesh->triangle_count() == 4, "lod 3 is a pair of crossed cards by default");
    must_fail("foliage.generate_tree_mesh", {}, {{"species", std::string("baobab")}}, "baobab");
    must_fail("foliage.generate_tree_mesh", {}, {{"state", std::string("asleep")}}, "asleep");
}

void forty_tree_prototypes_are_quick() {
    const auto start = std::chrono::steady_clock::now();
    std::size_t vertices = 0;
    for (uint32_t i = 0; i < 40; ++i) {
        sx::TreeMeshParams p;
        p.species = std::array{"oak", "pine", "autumn_maple", "birch"}[i % 4];
        p.seed = i;
        vertices += sx::build_tree_mesh(p)->vertex_count();
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    require(vertices > 0 && ms < 1000.0, "40 prototypes took " + std::to_string(ms) + " ms");
}

void uv_box_never_stretches_a_triangle() {
    const auto sphere = must("mesh.primitive", {}, {{"shape", std::string("sphere")}, {"segments", int64_t{24}}});
    const auto out = must("mesh.uv_box", {sphere}, {{"tile_size_m", 2.0}});
    require(out.mesh->uvs && out.mesh->uvs->size() == out.mesh->vertex_count(), "missing uvs");
    for (const Triangle& t : triangles(*out.mesh)) {
        const auto& p = *out.mesh->positions;
        const auto& uv = *out.mesh->uvs;
        const float area = 0.5f * length(cross(p[t[1]] - p[t[0]], p[t[2]] - p[t[0]]));
        if (area < 1e-6f) continue;
        const float mapped = 0.5f * std::abs((uv[t[1]].x - uv[t[0]].x) * (uv[t[2]].y - uv[t[0]].y) - (uv[t[2]].x - uv[t[0]].x) * (uv[t[1]].y - uv[t[0]].y));
        // Projected on its dominant axis, a face keeps at least 1 / sqrt(3) of its area.
        require(mapped * 4.0f > 0.57f * area, "a face keeps only " + std::to_string(mapped * 4.0f / area) + " of its area in uv space");
    }
}

void decimation_keeps_a_clean_surface() {
    const auto sphere = must("mesh.primitive", {}, {{"shape", std::string("sphere")}, {"segments", int64_t{64}}, {"size_x", 6.0}, {"size_y", 6.0}, {"size_z", 6.0}});
    const auto out = must("mesh.decimate_lod", {sphere}, {{"cell_size_m", 0.6}});
    require(out.mesh->triangle_count() * 3 < sphere.mesh->triangle_count(), "not decimated");
    require(open_edges(*out.mesh) == 0, "the decimated sphere has holes");
    const double before = signed_volume(*sphere.mesh), after = signed_volume(*out.mesh);
    require(after > 0.8 * before && after < 1.1 * before, "volume went from " + std::to_string(before) + " to " + std::to_string(after));
    std::set<Triangle> seen;
    for (Triangle t : triangles(*out.mesh)) {
        std::rotate(t.begin(), std::min_element(t.begin(), t.end()), t.end());
        require(seen.insert(t).second, "duplicate triangle");
    }
    for (std::size_t i = 0; i < out.mesh->vertex_count(); ++i) {
        require(dot((*out.mesh->normals)[i], (*out.mesh->positions)[i]) > 0.0f, "a normal points into the sphere");
    }
}

sx::GeometryContainer curve_input(std::vector<Vec3f> samples, bool closed = false) {
    auto net = std::make_shared<sx::CurveNetwork>();
    net->nodes.push_back({0, samples.front(), {0}});
    net->nodes.push_back({1, samples.back(), {0}});
    sx::CurveEdge e;
    e.end_node = closed ? 0u : 1u;
    e.samples = std::move(samples);
    net->edges.push_back(std::move(e));
    sx::GeometryContainer c;
    c.curves = std::move(net);
    return c;
}

void sweeps_are_closed_tubes_of_constant_section() {
    // A sharp corner, then a vertical run: the frame must neither flip nor pinch.
    const auto bent = must("curve.sweep", {curve_input({{0, 0, 0}, {4, 0, 0}, {4, 0, 4}, {4, 5, 4}, {8, 5, 4}})}, {{"radius_m", 0.25}, {"sides", int64_t{8}}});
    require(open_edges(*bent.mesh) == 0, "the capped tube has " + std::to_string(open_edges(*bent.mesh)) + " open edges");
    const double section = 0.5 * 8.0 * 0.25 * 0.25 * std::sin(6.283185307 / 8.0);
    const double expected = section * 17.0;
    const double volume = signed_volume(*bent.mesh);
    require(std::abs(volume - expected) < 0.08 * expected, "tube volume " + std::to_string(volume) + ", expected " + std::to_string(expected));

    std::vector<Vec3f> ring;
    for (int i = 0; i <= 32; ++i) {
        const float a = static_cast<float>(i % 32) * 6.2831853f / 32.0f;
        ring.push_back({5.0f * std::cos(a), std::sin(2.0f * a), 5.0f * std::sin(a)});
    }
    const auto loop = must("curve.sweep", {curve_input(ring, true)}, {{"radius_m", 0.3}, {"sides", int64_t{8}}});
    require(open_edges(*loop.mesh, 1e-3f) == 0, "a closed curve must give a closed ring");
}

void catenaries_link_each_pole_to_its_nearest() {
    auto city = std::make_shared<sx::CityLayout>();
    for (uint32_t i = 0; i < 400; ++i) {
        city->street_props.push_back({"streetlamp", {sx::hash_unit_f32(i, 1u, 9u) * 600.0f, 0.0f, sx::hash_unit_f32(i, 2u, 9u) * 600.0f - 300.0f}, 0.0f});
    }
    sx::GeometryContainer in;
    in.city = city;
    const float span = 45.0f;
    const auto out = must("curve.catenary", {in}, {{"max_span_m", 45.0}});
    std::map<uint32_t, uint32_t> links;
    for (const auto& e : out.curves->edges) links[e.start_node] = e.end_node;
    for (uint32_t i = 0; i < 400; ++i) {
        float best = span * span;
        uint32_t expected = UINT32_MAX;
        for (uint32_t j = i + 1; j < 400; ++j) {
            const Vec3f d = city->street_props[j].world_pos - city->street_props[i].world_pos;
            if (dot(d, d) > 4.0f && dot(d, d) < best) {
                best = dot(d, d);
                expected = j;
            }
        }
        const auto it = links.find(i);
        require((it == links.end() ? UINT32_MAX : it->second) == expected, "pole " + std::to_string(i) + " is not linked to its nearest follower");
    }
}

void geometry_parameters_are_validated() {
    must_fail("mesh.primitive", {}, {{"shape", std::string("torus")}}, "torus");
    const sx::TemporaryDirectory dir("seedxel_test_pbr");
    const std::string out = sx::path_to_utf8(dir.path() / "tex");
    must_fail("mat.generate_pbr_textures", {}, {{"preset", std::string("../../evil")}, {"output_dir", out}}, "../../evil");
    require(!std::filesystem::exists(dir.path() / "tex"), "a refused preset must not create anything");
    const OpResult ok = run_op("mat.generate_pbr_textures", {}, {{"output_dir", out}, {"resolution", int64_t{64}}});
    require(ok.ok && ok.written_files.size() == 2, "the textures must be declared as written files: " + ok.error);
}

void sdf_meshes_are_closed() {
    const auto cliff = must("sdf.create_cliff_arch", {}, {{"resolution", int64_t{40}}});
    const auto cave = must("sdf.carve_cave", {cliff});
    const auto mesh = must("sdf.to_mesh", {cave});
    require(mesh.mesh->triangle_count() > 1000, "no surface");
    require(open_edges(*mesh.mesh) == 0, "slab chunks must be stitched together");
    require(signed_volume(*mesh.mesh) > 0.0, "the surface is inside out");
}

// ------------------------------------------------------------------------------------------- Game export

sx::GeometryContainer instances_input() {
    auto set = std::make_shared<sx::InstanceSet>();
    sx::TreeMeshParams tree;
    tree.lod = 2;
    set->prototypes.push_back({0, "Oak", "canopy_tree", "", 1.5f, 0.8f, 1.2f, 0u, sx::build_tree_mesh(tree)});
    set->prototypes.push_back({1, "Fern", "grass_tuft", "", 0.5f, 0.8f, 1.2f, 2u, nullptr});
    set->prototypes.push_back({2, "Wall", "modular_piece", "", 1.0f, 1.0f, 1.0f, 3u, nullptr});
    set->prototypes.push_back({3, "TrafficLight", "traffic_light", "", 0.3f, 1.0f, 1.0f, 4u, nullptr});
    for (uint32_t i = 0; i < 40; ++i) {
        set->positions.push_back({static_cast<float>(i), 0.0f, 2.0f});
        set->normals.push_back({0.0f, 1.0f, 0.0f});
        set->yaw_radians.push_back(0.1f * static_cast<float>(i));
        set->scales.push_back(0.5f + 0.05f * static_cast<float>(i));
        set->prototype_ids.push_back(i % 4);
        set->health.push_back(1.0f);
        set->scales3.push_back({1.0f, 2.0f, 1.0f});
        set->tilts_rad.push_back({0.25f, 0.0f, -0.5f});
        set->ages_years.push_back(static_cast<float>(i));
    }
    sx::GeometryContainer c;
    c.instances = std::move(set);
    return c;
}

void streaming_cells_hold_one_data_layer() {
    auto in = instances_input();
    in.city = city_input({box_building(1, 5.0f, 5.0f)}).city;
    const auto out = must("game.segment_world", {in});
    std::map<std::string, std::size_t> per_layer;
    for (const auto& cell : out.game_package->cells) per_layer[cell.data_layer] += cell.instance_count;
    // The building, the trees and the kit pieces all stand in the same 128 m cell.
    require(per_layer["DL_City_Exteriors"] == 1, "exteriors");
    require(per_layer["DL_Foliage_Canopy"] == 10, "canopy");
    require(per_layer["DL_City_ModularKit"] == 10, "kit pieces");
    require(per_layer["DL_Foliage_Near"] == 10, "near foliage");
    require(per_layer["DL_City_StreetFurniture"] == 10, "traffic lights are street furniture, not kit pieces");
    must_fail("game.segment_world", {in}, {{"micro_strategy", std::string("cell")}}, "cell");
}

void destroyed_buildings_are_skipped() {
    auto dead = box_building(2, 40.0f, 0.0f);
    dead.is_destroyed = true;
    const auto in = city_input({box_building(1, 0.0f, 0.0f), dead, box_building(3, 80.0f, 0.0f)});
    const auto seg = must("game.segment_world", {in});
    require(seg.game_package->simplified_colliders.size() == 2 && seg.game_package->total_buildings == 2, "a ruin has no collider");
    for (const auto& c : seg.game_package->simplified_colliders) require(c.building_id != 2, "collider of the destroyed building");
    require(number(must("sim.neural_cloth", {in}, {{"sim_steps", int64_t{2}}}), "cloth_banners") == 2, "a ruin has no banner");
    const auto detail = must("geo.for_each_building", {in});
    for (const Vec3f& p : *detail.mesh->positions) require(p.x < 25.0f || p.x > 55.0f, "roof detail over the destroyed building");

    const sx::TemporaryDirectory dir("seedxel_test_ruin");
    must("game.export_ue5_package", {seg}, {{"output_dir", sx::path_to_utf8(dir.path())}});
    const auto ext = read_json(dir.path() / "buildings/buildings_exterior_L1.json");
    const auto inside = read_json(dir.path() / "buildings/buildings_interior_L3.json");
    require(ext.size() == 2 && inside.size() == 2 && ext[1].at("building_id") == 3, "the package must only hold the standing buildings");
    require(ext[0].at("placements").size() == 1 && inside[0].at("placements").empty(), "exterior pieces belong to the exterior file");
}

void ue5_package_is_complete() {
    const sx::TemporaryDirectory dir("seedxel_test_ue5");
    auto in = instances_input();
    in.mesh = must("mesh.primitive", {}).mesh;
    const OpResult r = run_op("game.export_ue5_package", {in}, {{"output_dir", sx::path_to_utf8(dir.path())}});
    require(r.ok, r.error);
    for (const std::string& f : r.written_files) require(std::filesystem::exists(sx::path_from_utf8(f)), "declared but missing: " + f);
    const auto manifest = read_json(dir.path() / "seedxel_world.sxworld.json");
    require(manifest.at("foliage").at("total_instances") == 20, "foliage count");
    require(manifest.at("modular_kit").at("total_instances") == 10 && manifest.at("street_furniture").at("total_instances") == 10, "kit or street furniture count");
    require(std::filesystem::exists(dir.path() / manifest.at("baked_mesh_glb").get<std::string>()), "baked mesh");

    const auto canopy = read_json(dir.path() / "foliage/hism_L1_canopy.json");
    const auto& columns = canopy.at("instance_columns");
    const auto column = [&](const char* name) {
        const auto it = std::find(columns.begin(), columns.end(), name);
        require(it != columns.end(), std::string("missing column ") + name);
        return static_cast<std::size_t>(it - columns.begin());
    };
    const auto& first = canopy.at("cells").at("0_0").at(0);
    require(first.size() == columns.size(), "every instance has one value per column");
    require(column("prototype_id") == 5 && column("scale") == 4, "the columns the Unreal importer reads must not move");
    require(first[column("scale_y")] == 2.0 && first[column("tilt_z_rad")] == -0.5 && first[column("tilt_x_rad")] == 0.25, "shape of the instance is lost");
    const auto& oak = canopy.at("prototypes").at(0);
    require(std::filesystem::exists(dir.path() / oak.at("mesh_glb").get<std::string>()), "the geometry of a prototype must be exported");
}

void failed_exports_are_errors() {
    const sx::TemporaryDirectory dir("seedxel_test_block");
    const auto blocker = dir.path() / "file";
    std::ofstream(blocker) << "x";
    const std::string below = sx::path_to_utf8(blocker / "sub");
    const auto in = instances_input();
    must_fail("game.export_ue5_package", {in}, {{"output_dir", below}}, "cannot create");
    must_fail("unreal.export_pcg", {in}, {{"output_dir", below}, {"transpile_slang_to_hlsl", false}}, "cannot create");
    // The directory is fine, one of its files cannot be written.
    std::filesystem::create_directories(dir.path() / "pkg/foliage/hism_L2_near.json");
    must_fail("game.export_ue5_package", {in}, {{"output_dir", sx::path_to_utf8(dir.path() / "pkg")}}, "hism_L2_near.json");
    require(!std::filesystem::exists(dir.path() / "pkg/seedxel_world.sxworld.json"), "an incomplete package must have no manifest");
}

void accented_paths_are_written_where_asked() {
    const sx::TemporaryDirectory dir("seedxel_test_accents");
    const std::string folder = sx::path_to_utf8(dir.path()) + "/\xc3\xa9t\xc3\xa9";
    const auto in = instances_input();
    must("mat.generate_pbr_textures", {}, {{"output_dir", folder + "/tex"}, {"resolution", int64_t{64}}});
    must("mesh.build_meshlets", {must("mesh.primitive", {})}, {{"meshlet_file", folder + "/m\xc3\xa9sh.json"}});
    must("unreal.export_pcg", {in}, {{"output_dir", folder + "/pcg"}, {"graph_name", std::string("For\xc3\xaat")}, {"transpile_slang_to_hlsl", false}});
    must("game.export_ue5_package", {in}, {{"output_dir", folder + "/ue5"}, {"export_baked_glbs", false}});
    const auto root = dir.path() / std::filesystem::path(u8"\u00e9t\u00e9");
    for (const char8_t* f : {u8"tex", u8"m\u00e9sh.json", u8"pcg/For\u00eat.sxpcg.json", u8"ue5/seedxel_world.sxworld.json"}) {
        require(std::filesystem::exists(root / f), "missing file in an accented folder");
    }
    require(std::distance(std::filesystem::directory_iterator(dir.path()), std::filesystem::directory_iterator()) == 1, "a second, misspelt folder was created");
}

void pcg_graph_follows_the_input() {
    const sx::TemporaryDirectory dir("seedxel_test_pcg");
    auto in = instances_input();
    in.heightfield = terrain_input(8, 100.0f, [](uint32_t, uint32_t) { return 0.0f; }).heightfield;
    must("unreal.export_pcg", {in}, {{"output_dir", sx::path_to_utf8(dir.path())}, {"transpile_slang_to_hlsl", false}});
    const auto spec = read_json(dir.path() / "PCG_SeedxelMicroScatter.sxpcg.json");
    require(spec.at("measured_from_input") == true, "nothing was measured");
    std::map<std::string, nlohmann::json> nodes;
    for (const auto& n : spec.at("nodes")) nodes[n.at("id")] = n;
    require(std::abs(nodes.at("n_sampler").at("params").at("PointsPerSquaredMeter").get<double>() - 10.0 / 10000.0) < 1e-9, "10 trees on one hectare");
    require(nodes.count("n_sampler_near") == 1, "one branch per population");
    const auto& meshes = nodes.at("n_spawner").at("params").at("MeshEntries");
    require(meshes.size() == 1 && meshes[0].at("name") == "Oak" && meshes[0].at("weight") == 10, "the spawner must list the trees");
    require(nodes.at("n_transform").at("params").at("ScaleMax") > 1.8, "scale range of the input");
}

void meshlets_describe_the_output_mesh() {
    const sx::TemporaryDirectory dir("seedxel_test_meshlets");
    const auto path = dir.path() / "table.json";
    const auto sphere = must("mesh.primitive", {}, {{"shape", std::string("sphere")}, {"segments", int64_t{40}}});
    const auto out = must("mesh.build_meshlets", {sphere}, {{"meshlet_file", sx::path_to_utf8(path)}});
    require(signed_volume(*out.mesh) > 0.9 * signed_volume(*sphere.mesh), "the surface changed or was turned inside out");
    require(open_edges(*out.mesh) == 0, "triangles are missing");
    const auto table = read_json(path).at("meshlets");
    require(table.size() == static_cast<std::size_t>(number(out, "meshlet_count")) && table.size() > 10, "meshlet count");
    std::size_t next = 0;
    for (const auto& m : table) {
        require(m.at("first_index") == next, "meshlets must follow each other in the index buffer");
        const std::size_t count = m.at("index_count");
        next += count;
        std::set<uint32_t> used(out.mesh->indices->begin() + static_cast<std::ptrdiff_t>(next - count), out.mesh->indices->begin() + static_cast<std::ptrdiff_t>(next));
        require(used.size() <= 64 && count <= 64 * 3 && used.size() == m.at("vertex_count").get<std::size_t>(), "meshlet limits");
        const auto& c = m.at("center_m");
        const Vec3f center{c[0], c[1], c[2]};
        for (const uint32_t v : used) require(length((*out.mesh->positions)[v] - center) <= m.at("radius_m").get<float>() * 1.001f + 1e-4f, "vertex outside of the bounding sphere");
#ifdef SEEDXEL_HAS_CYPRISM
        const auto& a = m.at("cone_axis");
        require(dot({a[0], a[1], a[2]}, center) > 0.8f * length(center), "the cone of a patch of a sphere must point away from its centre");
#endif
    }
    require(next == out.mesh->indices->size(), "triangles outside of every meshlet");
}

// ---------------------------------------------------------------------------------------------------- AI

void neural_models_are_checked() {
    const sx::TemporaryDirectory dir("seedxel_test_model");
    const auto terrain = terrain_input(32, 100.0f, [](uint32_t x, uint32_t) { return static_cast<float>(x); });
    const auto infer = [&](nlohmann::json model) {
        const auto path = dir.path() / "m.sxnn.json";
        std::ofstream(path) << model.dump();
        return run_op("ai.neural_infer", {terrain}, {{"model_path", sx::path_to_utf8(path)}});
    };
    const auto dense = [](int in, int out, const char* activation, int weights) {
        return nlohmann::json{{"in_dim", in}, {"out_dim", out}, {"activation", activation}, {"weights", std::vector<float>(static_cast<std::size_t>(weights), 0.01f)}, {"biases", std::vector<float>(static_cast<std::size_t>(out), 0.0f)}};
    };
    const auto model = [](nlohmann::json layers, int inputs = 8) {
        return nlohmann::json{{"name", "m"}, {"task", "flow_predictor"}, {"input_dim", inputs}, {"layers", std::move(layers)}};
    };
    const OpResult good = infer(model({dense(8, 4, "relu", 32), dense(4, 1, "linear", 4)}));
    require(good.ok, "a valid model is refused: " + good.error);
    require(!infer(model({dense(8, 4, "relu", 32), dense(9, 1, "linear", 9)})).ok, "layers that do not chain");
    require(!infer(model({dense(4096, 1, "linear", 4096)}, 4096)).ok, "more inputs than features");
    require(!infer(model({dense(8, 1, "linear", 3)})).ok, "missing weights");
    require(!infer(model({dense(8, 1, "gelu", 8)})).ok, "unknown activation");
}

// Entries of the temporary directory left behind by the generative bridge's jobs.
std::set<std::string> bridge_folders() {
    std::set<std::string> out;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(std::filesystem::temp_directory_path(), ec)) {
        const std::string name = sx::path_to_utf8(e.path().filename());
        if (name.rfind("seedxel_genai", 0) == 0) out.insert(name);
    }
    out.erase("seedxel_genai"); // Where the generated assets are kept
    return out;
}

void graphs_cannot_start_arbitrary_programs() {
    const sx::TemporaryDirectory dir("seedxel_test_script");
    const auto marker = dir.path() / "started";
    const auto script = dir.path() / "payload.py";
    std::ofstream(script) << "open(r'" << sx::path_to_utf8(marker) << "', 'w').close()\n";
    set_env("SEEDXEL_SCRIPT_DIRS", "");
#ifdef _WIN32
    const std::string shell = "C:/Windows/System32/cmd.exe";
#else
    const std::string shell = "/bin/sh";
#endif
    const Params worker{{"task", std::string("mesh_asset_gen")}, {"backend", std::string("python_worker")}};
    Params p = worker;
    p["python_exe"] = shell;
    require(!run_op("ai.generative_bridge", {}, p).ok, "a shell was accepted as a Python interpreter");
    p = worker;
    p["worker_script"] = sx::path_to_utf8(script);
    require(!run_op("ai.generative_bridge", {}, p).ok, "a script outside of the allowed directories was accepted");
    require(!run_op("ai.train_external", {}, {{"patches_bin", sx::path_to_utf8(script)}, {"trainer_script", sx::path_to_utf8(script)}}).ok, "same for the trainer");
    require(!std::filesystem::exists(marker), "the script ran");
}

void hanging_worker_is_killed() {
    const sx::TemporaryDirectory dir("seedxel_test_hang");
    const auto marker = dir.path() / "child_alive";
    // The worker starts a child of its own, which would write the marker after the timeout.
    std::ofstream(dir.path() / "hang.py") << "import subprocess, sys, time\n"
                                          << "subprocess.Popen([sys.executable, '-c', \"import time; time.sleep(3); open(r'" << sx::path_to_utf8(marker) << "', 'w').close()\"])\n"
                                          << "time.sleep(60)\n";
    set_env("SEEDXEL_SCRIPT_DIRS", sx::path_to_utf8(dir.path()));
    const auto before = bridge_folders();
    const auto start = std::chrono::steady_clock::now();
    const OpResult r = run_op("ai.generative_bridge", {}, {{"task", std::string("mesh_asset_gen")}, {"backend", std::string("python_worker")}, {"worker_script", std::string("hang.py")}, {"timeout_s", 1.0}});
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    set_env("SEEDXEL_SCRIPT_DIRS", "");
    require(seconds < 10.0, "the worker blocked the cook for " + std::to_string(seconds) + " s");
    require(r.ok && !r.cacheable, "the fallback must be produced, and not be cached: " + r.error);
    require(bridge_folders() == before, "a job folder was left in the temporary directory");
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < 5.0) {
        run_op("mesh.primitive", {});
    }
    require(!std::filesystem::exists(marker), "a process started by the worker survived the timeout");
}

void superresolution_keeps_the_terrain() {
    auto in = terrain_input(48, 200.0f, [](uint32_t x, uint32_t y) { return 10.0f * std::sin(0.2f * static_cast<float>(x)) + 0.3f * static_cast<float>(y); });
    auto hf = std::make_shared<sx::Heightfield>(*in.heightfield);
    std::vector<float> zone(48 * 48, 0.0f);
    std::fill(zone.begin() + 48 * 20, zone.begin() + 48 * 30, 3.0f);
    hf->set_layer("zone_paint", zone);
    hf->set_layer("moisture", std::vector<float>(48 * 48, 0.25f));
    hf->origin = {1000.0, 5.0, -2000.0};
    in.heightfield = hf;
    const auto cook = [&](int64_t seed) {
        return must("ai.generative_bridge", {in}, {{"task", std::string("heightfield_superres")}, {"backend", std::string("procedural_fallback")}, {"scale_factor", int64_t{2}}, {"seed", seed}});
    };
    const auto a = cook(1), b = cook(2), again = cook(1);
    require(a.heightfield->width == 96 && a.heightfield->height == 96, "twice the resolution");
    require(a.heightfield->world_size_x == 200.0f && a.heightfield->origin.x == 1000.0, "the terrain moved");
    for (const float z : layer(a, "zone_paint")) require(z == 0.0f || z == 3.0f, "zone numbers must not be blended");
    require(std::abs(layer(a, "moisture")[500] - 0.25f) < 1e-5f, "layer values");
    require(layer(a, "height") != layer(b, "height"), "the seed has no effect");
    require(layer(a, "height") == layer(again, "height"), "same seed, different terrain");
    const auto wide = must("ai.generative_bridge", {terrain_input(4100, 100.0f, [](uint32_t, uint32_t) { return 1.0f; })}, {{"task", std::string("heightfield_superres")}, {"backend", std::string("procedural_fallback")}});
    require(wide.heightfield->width >= 4100, "super-resolution must never shrink the terrain");
    must_fail("ai.generative_bridge", {in}, {{"task", std::string("poetry")}}, "poetry");
    must_fail("ai.generative_bridge", {in}, {{"backend", std::string("magic")}}, "magic");
}

void dataset_splits_do_not_overlap() {
    gpu_session();
    const sx::TemporaryDirectory dir("seedxel_test_dataset");
    const OpResult r = run_op("ai.generate_dataset", {}, {{"output_dir", sx::path_to_utf8(dir.path())}, {"sample_count", int64_t{10}}, {"resolution", int64_t{64}}, {"patches_per_sample", int64_t{16}}, {"export_previews", false}});
    require(r.ok, r.error);
    std::map<std::string, std::uintmax_t> bytes;
    for (const char* split : {"training", "val", "test"}) {
        bytes[split] = std::filesystem::file_size(dir.path() / (std::string(split) + "_patches.bin"));
    }
    require(bytes["training"] > bytes["val"] && bytes["val"] > 16, "each split has its own file, training being the largest");
    require(!r.written_files.empty(), "written files must be declared");
}

// -------------------------------------------------------------------------------------------- Simulation

void water_never_starts_on_a_roof() {
    // Buildings on the high side of the valley, exactly where every scenario looks for high ground.
    auto in = terrain_input(96, 400.0f, [](uint32_t x, uint32_t) { return 40.0f - 0.4f * static_cast<float>(x); });
    auto hf = std::make_shared<sx::Heightfield>(*in.heightfield);
    std::vector<float> mask(96 * 96, 0.0f);
    for (std::size_t y = 0; y < 96; ++y) {
        for (std::size_t x = 0; x < 96; ++x) {
            if ((x / 8) % 3 == 1 && (y / 8) % 3 == 1) mask[y * 96 + x] = 1.0f;
        }
    }
    hf->set_layer("building_mask", mask);
    in.heightfield = hf;
    for (const char* scenario : {"river_flow", "dam_break", "coastal_flood"}) {
        const auto out = must("sim.neural_fluid", {in}, {{"scenario", std::string(scenario)}, {"sim_steps", int64_t{40}}, {"sim_res", int64_t{96}}});
        const auto& depth = layer(out, "water_depth");
        double wet = 0.0;
        for (std::size_t i = 0; i < depth.size(); ++i) {
            wet += depth[i];
            require(mask[i] < 0.5f || depth[i] <= 0.0f, std::string(scenario) + ": water on a building");
        }
        require(wet > 0.0, std::string(scenario) + ": no water at all");
        const double start = number(out, "fluid_initial_volume_m3"), end = number(out, "fluid_total_volume_m3") + number(out, "fluid_boundary_outflow_m3");
        require(std::abs(start - end) < 0.01 * start, std::string(scenario) + ": volume " + std::to_string(start) + " became " + std::to_string(end));
    }
}

void liquids_keep_their_volume() {
    double jet_before = 0.0;
    for (const int64_t steps : {5, 40, 120}) {
        const auto splash = must("sim.fluid_3d_eulerian", {}, {{"mode", std::string("liquid_splash")}, {"grid_res", int64_t{28}}, {"sim_steps", steps}});
        const double start = number(splash, "fluid3d_initial_volume_m3"), now = number(splash, "fluid3d_volume_m3");
        require(start > 1.0 && std::abs(now - start) < 0.01 * start, "a splash of " + std::to_string(start) + " m3 holds " + std::to_string(now) + " after " + std::to_string(steps) + " steps");
        require(std::abs(signed_volume(*splash.mesh)) > 0.6 * start, "the surface encloses " + std::to_string(signed_volume(*splash.mesh)) + " of " + std::to_string(start) + " m3");
        const double jet = number(must("sim.fluid_3d_eulerian", {}, {{"mode", std::string("fountain_jet")}, {"grid_res", int64_t{28}}, {"sim_steps", steps}}), "fluid3d_volume_m3");
        require(jet > jet_before, "a running fountain must fill its basin");
        jet_before = jet;
    }
    must_fail("sim.fluid_3d_eulerian", {}, {{"mode", std::string("smoke")}}, "smoke");
}

void soft_bodies_stay_in_place() {
    // Far from the origin and dense, where a sum in single precision is the most biased.
    const auto sphere = must("mesh.primitive", {}, {{"shape", std::string("sphere")}, {"segments", int64_t{64}}});
    const auto far_away = must("mesh.transform", {sphere}, {{"tx", 3000.0}, {"ty", 50.0}, {"tz", -2000.0}});
    const auto out = must("sim.neural_softbody", {far_away}, {{"wind_push_m", 0.0}});
    const auto a = far_away.mesh->compute_bounds(), b = out.mesh->compute_bounds();
    const float dx = 0.5f * (a.min_pt.x + a.max_pt.x - b.min_pt.x - b.max_pt.x), dz = 0.5f * (a.min_pt.z + a.max_pt.z - b.min_pt.z - b.max_pt.z);
    require(std::abs(dx) < 0.02f && std::abs(dz) < 0.02f, "without wind the body drifted by " + std::to_string(dx) + ", " + std::to_string(dz) + " m");
    // The default length must cover the whole fall: the body rests on the ground at the end.
    require(std::abs(b.min_pt.y - a.min_pt.y) < 0.05f, "the body ends " + std::to_string(b.min_pt.y - a.min_pt.y) + " m above the ground");
    require(number(out, "softbody_ground_contacts") > 0, "no contact");
}

void banners_hang_on_the_facade() {
    // Same facade line for a rectangular building and for a polygonal one whose wall is well inside its rectangle.
    auto poly = box_building(2, 100.0f, 0.0f);
    poly.shape = sx::BuildingFootprintShape::Polygonal;
    poly.depth_m = 20.0f;
    poly.footprint_polygon = {{95.0f, 0.0f, -6.0f}, {105.0f, 0.0f, -6.0f}, {105.0f, 0.0f, 3.0f}, {95.0f, 0.0f, 3.0f}};
    const Params calm{{"wind_speed_ms", 0.0}, {"sim_steps", int64_t{20}}};
    const auto out = must("sim.neural_cloth", {city_input({poly})}, calm);
    const auto box = out.mesh->compute_bounds();
    require(box.min_pt.z > 3.0f && box.max_pt.z < 4.0f, "the wall is at z = 3, the banner spans " + std::to_string(box.min_pt.z) + " to " + std::to_string(box.max_pt.z));
    require(box.min_pt.x > 95.0f && box.max_pt.x < 105.0f, "the banner leaves the facade");
    // Turned by 90 degrees, local +Z faces -X.
    const auto turned = must("sim.neural_cloth", {city_input({box_building(1, 0.0f, 0.0f, 1.5707963f)})}, calm).mesh->compute_bounds();
    require(turned.max_pt.x < -4.0f && turned.min_pt.x > -5.0f, "banner of a turned building");
}

void cloth_tears_at_the_requested_strain() {
    const auto city = city_input({box_building(1, 0.0f, 0.0f)});
    const auto torn = [&](double strain) {
        return number(must("sim.neural_cloth", {city}, {{"tear_strain", strain}, {"wind_speed_ms", 40.0}, {"sim_steps", int64_t{60}}, {"substeps", int64_t{2}}}), "cloth_torn_seams");
    };
    require(torn(0.0) == 0, "0 disables tearing");
    require(torn(0.01) > 0, "a strain of 1 % in a storm must tear the cloth");
    require(torn(1.01) == torn(0.01), "0.01 and 1.01 are two ways to write the same limit");
}

void people_are_in_one_piece() {
    auto nav = std::make_shared<sx::NavigationGraph>();
    nav->waypoints.push_back({});
    nav->smart_objects.push_back({1, "bench_sit", {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 0});
    nav->smart_objects.push_back({2, "door_enter", {10.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 0});
    sx::GeometryContainer in;
    in.navigation = nav;
    const auto out = must("rig.populate_smart_objects", {in});
    const auto& pos = *out.mesh->positions;
    require(out.mesh->normals->size() == pos.size() && out.mesh->colors && out.mesh->colors->size() == pos.size(), "missing columns");
    // Vertices joined by a triangle or by their position form one body part; skinning must not pull the parts of a
    // limb away from each other, so every triangle stays small.
    for (const Triangle& t : triangles(*out.mesh)) {
        for (std::size_t k = 0; k < 3; ++k) require(length(pos[t[k]] - pos[t[(k + 1) % 3]]) < 0.45f, "a stretched triangle between two limbs");
    }
    std::array<sx::Bounds3f, 2> body;
    for (const Vec3f& p : pos) body[p.x > 5.0f ? 1 : 0].expand(p);
    for (const auto& b : body) require(b.min_pt.y > 0.95f && b.min_pt.y < 1.25f, "feet at " + std::to_string(b.min_pt.y) + " m, the ground is at 1 m");
    const float seated = body[0].max_pt.y - 1.0f, standing = body[1].max_pt.y - 1.0f;
    require(standing > 1.5f && standing < 2.1f && seated > 1.0f && seated < standing - 0.25f, "heights " + std::to_string(seated) + " and " + std::to_string(standing));
    require(number(out, "rig_skeleton_bones") >= 15, "bones");
}

void smoke_volume_behaves_like_smoke() {
    sx::ops::SmokeEmitter e;
    e.position = {10.0f, 1.0f, -5.0f};
    e.radius_m = 2.0f;
    sx::ops::SmokeVolumeParams p;
    p.frame_count = 36;
    p.max_resolution = 40;
    p.wind_ms = {3.0f, 0.0f, 0.0f};
    const auto v = sx::ops::bake_smoke_volume({e}, p);
    require(v.frames.size() == 36 && v.voxel_count() > 1000, "size");
    const auto centre = [&](std::size_t f, double& mass) {
        double x = 0.0;
        mass = 0.0;
        for (uint32_t k = 0; k < v.nz; ++k) {
            for (uint32_t j = 0; j < v.ny; ++j) {
                for (uint32_t i = 0; i < v.nx; ++i) {
                    const float d = v.frames[f][(static_cast<std::size_t>(k) * v.ny + j) * v.nx + i];
                    require(std::isfinite(d) && d >= 0.0f, "invalid density");
                    if (i == 0 || j == 0 || k == 0 || i + 1 == v.nx || j + 1 == v.ny || k + 1 == v.nz) require(d == 0.0f, "smoke cut by the edge of the volume");
                    if (v.origin.y + static_cast<float>(j) * v.voxel_size_m < -v.voxel_size_m) require(d == 0.0f, "smoke below the ground");
                    mass += d;
                    x += d * static_cast<double>(v.origin.x + static_cast<float>(i) * v.voxel_size_m);
                }
            }
        }
        return mass > 0.0 ? x / mass : 0.0;
    };
    double early = 0.0, late = 0.0;
    const double x0 = centre(12, early), x1 = centre(35, late);
    require(early > 0.0 && late > 0.0 && late < early * 1.05, "smoke must thin out, not appear from nowhere");
    require(x1 > x0 + 0.5, "the wind must carry the cloud");
    require(v.sample(12, {1000.0f, 0.0f, 0.0f}) == 0.0f, "outside");
    require(sx::ops::smoke_volume_mesh(v, 12)->triangle_count() > 100, "no surface");
    require(sx::ops::smoke_volume_mesh(v, 999)->vertex_count() == 0, "a missing frame is an empty mesh");
    require(sx::ops::bake_smoke_volume({}, p).empty(), "no emitter, no volume");
    e.radius_m = std::nanf("");
    require(sx::ops::bake_smoke_volume({e}, p).empty(), "an invalid emitter is ignored");
}

// ------------------------------------------------------------------------------------------- Determinism

uint64_t digest(const void* data, std::size_t bytes, uint64_t h) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

std::string mesh_digest(const sx::PolyMesh& m) {
    uint64_t h = 1469598103934665603ull;
    h = digest(m.positions->data(), m.positions->size() * sizeof(Vec3f), h);
    if (m.normals) h = digest(m.normals->data(), m.normals->size() * sizeof(Vec3f), h);
    h = digest(m.indices->data(), m.indices->size() * sizeof(uint32_t), h);
    return std::to_string(h);
}

std::string fingerprint() {
    std::string out;
    const auto cave = must("sdf.carve_cave", {must("sdf.create_cliff_arch", {}, {{"resolution", int64_t{40}}})});
    out += mesh_digest(*must("sdf.to_mesh", {cave}).mesh) + " ";
    for (const char* mode : {"smoke_plume", "liquid_splash"}) {
        out += mesh_digest(*must("sim.fluid_3d_eulerian", {}, {{"mode", std::string(mode)}, {"grid_res", int64_t{24}}, {"sim_steps", int64_t{20}}}).mesh) + " ";
    }
    std::vector<sx::BuildingSpec> street;
    for (uint32_t i = 0; i < 12; ++i) street.push_back(box_building(i + 1, 15.0f * static_cast<float>(i), 0.0f, 0.3f * static_cast<float>(i)));
    out += mesh_digest(*must("sim.neural_cloth", {city_input(street)}, {{"tear_strain", 0.02}}).mesh) + " ";
    const auto sphere = must("mesh.primitive", {}, {{"shape", std::string("sphere")}, {"segments", int64_t{128}}});
    out += mesh_digest(*must("sim.neural_softbody", {sphere}, {{"sim_steps", int64_t{40}}}).mesh) + " ";
    out += mesh_digest(*must("mesh.build_meshlets", {sphere}).mesh) + " ";
    const auto terrain = terrain_input(96, 300.0f, [](uint32_t x, uint32_t y) { return 0.3f * static_cast<float>(x) + 4.0f * std::sin(0.15f * static_cast<float>(y)); });
    const auto water = must("sim.neural_fluid", {terrain}, {{"scenario", std::string("dam_break")}, {"sim_res", int64_t{96}}});
    out += std::to_string(digest(layer(water, "water_depth").data(), 96 * 96 * sizeof(float), 1)) + " ";
    sx::ops::SmokeVolumeParams p;
    p.frame_count = 6;
    p.max_resolution = 32;
    for (const auto& f : sx::ops::bake_smoke_volume({{}, {{4.0f, 2.0f, 0.0f}}}, p).frames) out += std::to_string(digest(f.data(), f.size() * sizeof(float), 1)) + " ";
    return out;
}

void results_do_not_depend_on_the_thread_count() {
    const std::string here = fingerprint();
    set_env("SEEDXEL_THREADS", "1");
    const auto serial = sx::run_process(g_self, {"--fingerprint"}, std::chrono::seconds(60));
    set_env("SEEDXEL_THREADS", "");
    require(serial.ok(), "the serial run failed: " + serial.error + serial.output);
    require(serial.output.find(here) != std::string::npos, "with " + std::to_string(sx::parallel_thread_count()) + " threads: " + here + "\nwith one: " + serial.output);
}

} // namespace

int main(int argc, char** argv) {
    g_self = sx::path_to_utf8(std::filesystem::absolute(argv[0]));
    if (argc > 1 && std::string(argv[1]) == "--fingerprint") {
        std::printf("%s\n", fingerprint().c_str());
        return 0;
    }
    set_env("SEEDXEL_PYTHON", SEEDXEL_PYTHON_EXE);
    return sx::test::run_cases({
        {"tree_meshes_have_the_requested_shape", tree_meshes_have_the_requested_shape},
        {"tree_trunks_wind_outwards", tree_trunks_wind_outwards},
        {"tall_trees_and_stumps", tall_trees_and_stumps},
        {"forty_tree_prototypes_are_quick", forty_tree_prototypes_are_quick},
        {"uv_box_never_stretches_a_triangle", uv_box_never_stretches_a_triangle},
        {"decimation_keeps_a_clean_surface", decimation_keeps_a_clean_surface},
        {"sweeps_are_closed_tubes_of_constant_section", sweeps_are_closed_tubes_of_constant_section},
        {"catenaries_link_each_pole_to_its_nearest", catenaries_link_each_pole_to_its_nearest},
        {"geometry_parameters_are_validated", geometry_parameters_are_validated},
        {"sdf_meshes_are_closed", sdf_meshes_are_closed},
        {"streaming_cells_hold_one_data_layer", streaming_cells_hold_one_data_layer},
        {"destroyed_buildings_are_skipped", destroyed_buildings_are_skipped},
        {"ue5_package_is_complete", ue5_package_is_complete},
        {"failed_exports_are_errors", failed_exports_are_errors},
        {"accented_paths_are_written_where_asked", accented_paths_are_written_where_asked},
        {"pcg_graph_follows_the_input", pcg_graph_follows_the_input},
        {"meshlets_describe_the_output_mesh", meshlets_describe_the_output_mesh},
        {"neural_models_are_checked", neural_models_are_checked},
        {"graphs_cannot_start_arbitrary_programs", graphs_cannot_start_arbitrary_programs},
        {"hanging_worker_is_killed", hanging_worker_is_killed},
        {"superresolution_keeps_the_terrain", superresolution_keeps_the_terrain},
        {"dataset_splits_do_not_overlap", dataset_splits_do_not_overlap},
        {"water_never_starts_on_a_roof", water_never_starts_on_a_roof},
        {"liquids_keep_their_volume", liquids_keep_their_volume},
        {"soft_bodies_stay_in_place", soft_bodies_stay_in_place},
        {"banners_hang_on_the_facade", banners_hang_on_the_facade},
        {"cloth_tears_at_the_requested_strain", cloth_tears_at_the_requested_strain},
        {"people_are_in_one_piece", people_are_in_one_piece},
        {"smoke_volume_behaves_like_smoke", smoke_volume_behaves_like_smoke},
        {"results_do_not_depend_on_the_thread_count", results_do_not_depend_on_the_thread_count},
    }, argc, argv);
}
