#include "test_support.hpp"

#include "sx/core/city.hpp"
#include "sx/core/parallel.hpp"
#include "sx/core/tree_mesh.hpp"
#include "sx/ops/world_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace sx;
using sx::test::require;

const graph::OperatorRegistry& registry() {
    static const graph::OperatorRegistry reg = [] {
        graph::OperatorRegistry r;
        ops::register_world_operators(r);
        return r;
    }();
    return reg;
}

graph::OpResult run(const std::string& type, const GeometryContainer& input, const std::map<std::string, graph::ParamValue>& params = {}) {
    const graph::OperatorDef* def = registry().find(type);
    require(def != nullptr, "unknown operator " + type);
    graph::NodeInstance node;
    node.id = 1;
    node.type = type;
    for (const auto& p : def->params) node.params[p.name] = p.default_value;
    for (const auto& [name, value] : params) {
        require(node.params.count(name) == 1, type + " has no parameter " + name);
        node.params[name] = value;
    }
    return def->execute(node, {input}, graph::EvalContext{});
}

GeometryContainer run_ok(const std::string& type, const GeometryContainer& input, const std::map<std::string, graph::ParamValue>& params = {}) {
    graph::OpResult r = run(type, input, params);
    require(r.ok, type + ": " + r.error);
    return r.output;
}

template <typename Fn>
std::shared_ptr<Heightfield> make_field(uint32_t n, float world, Fn&& height) {
    auto hf = std::make_shared<Heightfield>();
    hf->width = hf->height = n;
    hf->world_size_x = hf->world_size_z = world;
    std::vector<float> h(static_cast<std::size_t>(n) * n);
    const float cell = world / static_cast<float>(n - 1);
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) h[static_cast<std::size_t>(y) * n + x] = height(static_cast<float>(x) * cell, static_cast<float>(y) * cell);
    }
    hf->set_layer("height", std::move(h));
    return hf;
}

template <typename Fn>
void add_layer(Heightfield& hf, const char* name, Fn&& value) {
    std::vector<float> v(static_cast<std::size_t>(hf.width) * hf.height);
    for (uint32_t y = 0; y < hf.height; ++y) {
        for (uint32_t x = 0; x < hf.width; ++x) v[static_cast<std::size_t>(y) * hf.width + x] = value(static_cast<float>(x) * hf.cell_size_x(), static_cast<float>(y) * hf.cell_size_z());
    }
    hf.set_layer(name, std::move(v));
}

float layer_at(const GeometryContainer& g, const char* name, float x, float z) {
    const auto col = g.heightfield->layer(name);
    require(col != nullptr, std::string("missing layer ") + name);
    const auto gx = static_cast<std::size_t>(std::lround(x / g.heightfield->cell_size_x())), gz = static_cast<std::size_t>(std::lround(z / g.heightfield->cell_size_z()));
    return (*col)[gz * g.heightfield->width + gx];
}

// A river along z = 200, 24 m wide and 4 m deep, in a 400 m plain at 20 m.
std::shared_ptr<Heightfield> river_plain() {
    const auto depth = [](float, float z) { return std::max(0.0f, 1.0f - std::abs(z - 200.0f) / 12.0f); };
    auto hf = make_field(201, 400.0f, [&](float x, float z) { return 20.0f - 4.0f * depth(x, z); });
    add_layer(*hf, "water_mask", depth);
    add_layer(*hf, "water_depth", [&](float x, float z) { return 3.0f * depth(x, z); });
    return hf;
}

uint32_t add_node(CurveNetwork& net, float x, float z, float y = 20.0f) {
    const uint32_t id = static_cast<uint32_t>(net.nodes.size());
    net.nodes.push_back({id, {x, y, z}, {}});
    return id;
}

void add_edge(CurveNetwork& net, uint32_t a, uint32_t b, RoadClass rc, float width, float sidewalk, uint32_t lanes = 2) {
    CurveEdge e;
    e.id = static_cast<uint32_t>(net.edges.size());
    e.start_node = a;
    e.end_node = b;
    e.road_class = rc;
    e.width = width;
    e.sidewalk_width = sidewalk;
    e.lanes = lanes;
    for (int k = 0; k <= 8; ++k) {
        const float t = static_cast<float>(k) / 8.0f;
        e.samples.push_back(net.nodes[a].position + (net.nodes[b].position - net.nodes[a].position) * t);
    }
    net.nodes[a].incident_edges.push_back(e.id);
    net.nodes[b].incident_edges.push_back(e.id);
    net.edges.push_back(std::move(e));
}

// One street along z = 100 from x = 40 to x = 360
std::shared_ptr<CurveNetwork> one_street() {
    auto net = std::make_shared<CurveNetwork>();
    const uint32_t a = add_node(*net, 40.0f, 100.0f), b = add_node(*net, 360.0f, 100.0f);
    add_edge(*net, a, b, RoadClass::Street, 7.0f, 2.0f);
    return net;
}

void check_topology(const CurveNetwork& net) {
    std::vector<std::size_t> uses(net.nodes.size(), 0);
    for (std::size_t i = 0; i < net.edges.size(); ++i) {
        const CurveEdge& e = net.edges[i];
        require(e.id == i, "edge ids must match their index");
        if (e.road_class == RoadClass::River) continue;
        require(e.start_node < net.nodes.size() && e.end_node < net.nodes.size(), "edge without nodes");
        require(e.samples.size() >= 2, "edge without samples");
        for (const auto& [node, p] : {std::pair{e.start_node, e.samples.front()}, std::pair{e.end_node, e.samples.back()}}) {
            const Vec3f d = net.nodes[node].position - p;
            require(std::abs(d.x) + std::abs(d.y) + std::abs(d.z) < 0.02f, "edge end does not touch its node");
            const auto& inc = net.nodes[node].incident_edges;
            require(std::find(inc.begin(), inc.end(), e.id) != inc.end(), "node does not know its edge");
            ++uses[node];
        }
    }
    for (std::size_t i = 0; i < net.nodes.size(); ++i) require(net.nodes[i].incident_edges.size() == uses[i], "stale incident edge");
}

bool connected(const CurveNetwork& net) {
    std::vector<uint32_t> group(net.nodes.size());
    for (uint32_t i = 0; i < group.size(); ++i) group[i] = i;
    const auto root = [&](uint32_t i) {
        while (group[i] != i) i = group[i];
        return i;
    };
    for (const CurveEdge& e : net.edges) {
        if (e.road_class != RoadClass::River) group[root(e.start_node)] = root(e.end_node);
    }
    std::set<uint32_t> roots;
    for (uint32_t i = 0; i < group.size(); ++i) roots.insert(root(i));
    return roots.size() == 1;
}

// ---------------------------------------------------------------------------------------------------------------- roads

void spline_bridges_water_and_joins_roads() {
    GeometryContainer in;
    in.heightfield = river_plain();
    in.curves = one_street();
    const auto out = run_ok("edit.draw_road_spline", in, {{"points_json", std::string("[{\"x\":200,\"z\":40},{\"x\":205,\"z\":180},{\"x\":200,\"z\":340}]")}, {"road_class", std::string("street")}});
    const CurveNetwork& net = *out.curves;
    check_topology(net);
    require(connected(net), "the drawn road must share a node with the street it crosses");
    require(out.metadata.at("drawn_spline_junctions") == "1", "exactly one junction expected");
    require(net.intersection_count() == 1, "the crossing must be an intersection");

    std::size_t bridges = 0;
    for (const CurveEdge& e : net.edges) {
        for (std::size_t i = 0; i < e.samples.size(); ++i) {
            const Vec3f& p = e.samples[i];
            if (std::abs(p.z - 200.0f) < 11.0f) require(e.is_bridge, "a road over water must be a bridge");
            if (std::abs(p.z - 200.0f) < 6.0f) require(p.y > 19.5f, "the deck must clear the water, y = " + std::to_string(p.y));
        }
        if (!e.is_bridge) continue;
        ++bridges;
        for (const Vec3f& p : {e.samples.front(), e.samples.back()}) {
            require(std::abs(p.z - 200.0f) > 12.0f && std::abs(p.z - 200.0f) < 40.0f, "abutments belong on the banks");
        }
    }
    require(bridges == 1, "one bridge expected");

    const auto graded = run_ok("roads.grade_terrain", out);
    for (float x = 150.0f; x <= 250.0f; x += 2.0f) {
        require(layer_at(graded, "height", x, 200.0f) < 16.5f, "grading must not dam the river");
    }
}

void spline_ends_snap_and_classes_are_checked() {
    GeometryContainer in;
    in.heightfield = make_field(101, 400.0f, [](float, float) { return 20.0f; });
    in.curves = one_street();
    // Ends 6 m short of the street
    const auto near = run_ok("edit.draw_road_spline", in, {{"points_json", std::string("[{\"x\":120,\"z\":106},{\"x\":120,\"z\":300}]")}});
    check_topology(*near.curves);
    require(connected(*near.curves) && near.curves->edges.size() == 3, "an end close to a road must be attached to it");
    // Ends on an existing end node: no new node there
    const auto end = run_ok("edit.draw_road_spline", in, {{"points_json", std::string("[{\"x\":42,\"z\":102},{\"x\":60,\"z\":300}]")}});
    require(end.curves->nodes.size() == 3 && end.curves->edges.size() == 2, "an end close to a node must reuse it");
    const auto apart = run_ok("edit.draw_road_spline", in, {{"points_json", std::string("[{\"x\":120,\"z\":106},{\"x\":120,\"z\":300}]")}, {"connect", false}});
    require(!connected(*apart.curves), "connect = false must leave the road alone");
    // A viaduct passes over
    const auto over = run_ok("edit.draw_road_spline", in, {{"points_json", std::string("[{\"x\":200,\"z\":40},{\"x\":200,\"z\":300}]")}, {"elevated", true}});
    require(over.curves->edges.size() == 2 && over.curves->edges[1].is_elevated, "a viaduct is one elevated edge without junction");
    // A rail does not join a street, a river is not part of the street graph
    const auto rail = run_ok("edit.draw_road_spline", in, {{"points_json", std::string("[{\"x\":200,\"z\":40},{\"x\":200,\"z\":300}]")}, {"road_class", std::string("Rail")}});
    require(!connected(*rail.curves), "a rail must not share a node with a street");
    const auto river = run_ok("edit.draw_road_spline", in, {{"points_json", std::string("[{\"x\":200,\"z\":40},{\"x\":200,\"z\":300}]")}, {"road_class", std::string("River")}});
    require(river.curves->nodes.size() == 2 && river.curves->edges.back().start_node == UINT32_MAX, "a river adds no street node");
    // A drawn river is crossed by a bridge even without a water mask
    const auto bridge = run_ok("edit.draw_road_spline", river, {{"points_json", std::string("[{\"x\":100,\"z\":200},{\"x\":300,\"z\":200}]")}});
    require(bridge.metadata.at("drawn_spline_bridges") == "1", "river curves need bridges too");

    const auto bad = run("edit.draw_road_spline", in, {{"points_json", std::string("[]")}, {"road_class", std::string("Motorway")}});
    require(!bad.ok && bad.error.find("Motorway") != std::string::npos && bad.error.find("Avenue") != std::string::npos, "unknown class must be refused");
    const auto pattern = run("roads.generate_network", in, {{"pattern", std::string("spiral")}});
    require(!pattern.ok && pattern.error.find("spiral") != std::string::npos, "unknown pattern must be refused");
}

void radial_network_bridges_rivers() {
    GeometryContainer in;
    auto hf = make_field(257, 1024.0f, [](float, float z) { return 20.0f - 4.0f * std::max(0.0f, 1.0f - std::abs(z - 640.0f) / 12.0f); });
    add_layer(*hf, "water_mask", [](float, float z) { return std::max(0.0f, 1.0f - std::abs(z - 640.0f) / 12.0f); });
    in.heightfield = hf;
    const std::string pattern_names[] = {"radial", "grid", "organic_city"};
    for (const std::string& pattern : pattern_names) {
        const auto out = run_ok("roads.generate_network", in, {{"pattern", pattern}});
        std::size_t crossings = 0;
        for (const CurveEdge& e : out.curves->edges) {
            bool below = false, above = false;
            for (const Vec3f& p : e.samples) (p.z < 640.0f ? below : above) = true;
            if (!below || !above) continue;
            ++crossings;
            require(e.is_bridge, pattern + ": an edge crosses the river without a bridge");
        }
        require(crossings > 0, pattern + ": the test needs a crossing");
    }
}

void road_mesh_faces_up() {
    GeometryContainer in;
    in.heightfield = make_field(101, 400.0f, [](float, float) { return 20.0f; });
    auto net = one_street();
    const uint32_t c = add_node(*net, 200.0f, 300.0f, 32.0f);
    add_edge(*net, 1, c, RoadClass::Rail, 5.0f, 0.0f);
    in.curves = net;
    for (const bool detailed : {false, true}) {
        const auto out = run_ok("roads.to_mesh", in, {{"intersections", detailed}});
        const PolyMesh& m = *out.mesh;
        require(m.triangle_count() > 20, "road mesh is empty");
        std::size_t up = 0;
        for (std::size_t t = 0; t < m.indices->size(); t += 3) {
            const Vec3f& a = (*m.positions)[(*m.indices)[t]];
            const Vec3f u = (*m.positions)[(*m.indices)[t + 1]] - a, v = (*m.positions)[(*m.indices)[t + 2]] - a;
            const Vec3f n{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
            const Vec3f& vn = (*m.normals)[(*m.indices)[t]];
            require(n.x * vn.x + n.y * vn.y + n.z * vn.z > 0.0f, "winding and normal disagree");
            require(n.y > -1.0e-3f, "a road triangle faces down");
            if (n.y > 1.0e-3f) ++up;
        }
        require(up * (detailed ? 3 : 1) >= m.triangle_count(), "most road triangles must face up");
    }
}

std::shared_ptr<CurveNetwork> crossroads() {
    auto net = std::make_shared<CurveNetwork>();
    const uint32_t c = add_node(*net, 200.0f, 200.0f);
    add_edge(*net, c, add_node(*net, 320.0f, 200.0f), RoadClass::Avenue, 10.0f, 2.5f);
    add_edge(*net, add_node(*net, 80.0f, 200.0f), c, RoadClass::Avenue, 10.0f, 2.5f);
    add_edge(*net, c, add_node(*net, 200.0f, 320.0f), RoadClass::Highway, 14.0f, 1.5f, 4);
    add_edge(*net, add_node(*net, 200.0f, 80.0f), c, RoadClass::Highway, 14.0f, 1.5f, 4);
    // T junction of a street with the east avenue's far end
    add_edge(*net, 1, add_node(*net, 390.0f, 200.0f), RoadClass::Avenue, 10.0f, 2.5f);
    add_edge(*net, 1, add_node(*net, 320.0f, 300.0f), RoadClass::Street, 7.0f, 2.0f);
    return net;
}

void intersections_have_surfaces_and_signals() {
    GeometryContainer in;
    in.heightfield = make_field(101, 400.0f, [](float, float) { return 20.0f; });
    in.curves = crossroads();
    auto kit = std::make_shared<InstanceSet>();
    kit->prototypes.push_back({0u, "Wall", "modular_piece", "", 1.0f, 1.0f, 1.0f, 3u, nullptr});
    kit->positions.push_back({10.0f, 20.0f, 10.0f});
    kit->prototype_ids.push_back(0u);
    in.instances = kit;

    const auto out = run_ok("roads.generate_intersections", in);
    require(out.curves->junctions.size() == 2, "two junctions expected");
    const RoadJunction& major = out.curves->junctions[0];
    const RoadJunction& minor = out.curves->junctions[1];
    require(major.approaches.size() == 4 && minor.approaches.size() == 3, "wrong approach count");
    for (const JunctionApproach& a : major.approaches) {
        require(a.control == JunctionControl::TrafficLight, "the crossing of two arterials needs lights");
        require(a.has_crosswalk && a.stop_line_m > a.crosswalk_m, "vehicles stop before the crosswalk");
        const CurveEdge& e = out.curves->edges[a.edge_id];
        const Vec3f d = a.mouth - major.center;
        require(std::abs(std::hypot(d.x, d.z) - a.trim_m) < 0.1f, "mouth and trim disagree");
        // The mouth lies outside the crossing road
        require(a.trim_m > (e.road_class == RoadClass::Avenue ? 8.5f : 7.5f), "approach overlaps the crossing road");
    }
    std::size_t stops = 0;
    for (const JunctionApproach& a : minor.approaches) {
        const bool street = out.curves->edges[a.edge_id].road_class == RoadClass::Street;
        require((a.control == JunctionControl::Stop) == street, "only the street stops at the avenue");
        stops += a.control == JunctionControl::Stop;
    }
    require(stops == 1, "one stop sign expected");

    const InstanceSet& set = *out.instances;
    require(set.count() == 1u + 6u + 1u, "kit piece + 6 lights (two on the four-lane roads) + 1 stop sign, got " + std::to_string(set.count()));
    require(set.prototypes[set.prototype_ids[0]].name == "Wall", "upstream instances must survive");
    for (std::size_t i = 1; i < set.count(); ++i) {
        const InstancePrototype& p = set.prototypes[set.prototype_ids[i]];
        require(p.id == set.prototype_ids[i] && p.mesh && p.mesh->triangle_count() > 0, "furniture needs its own mesh");
        // Off the carriageway, facing away from the junction
        const Vec3f& pos = set.positions[i];
        for (const CurveEdge& e : out.curves->edges) {
            for (std::size_t k = 1; k < e.samples.size(); ++k) {
                const Vec3f a = e.samples[k - 1], b = e.samples[k];
                const Vec3f ab = b - a;
                const float t = std::clamp(((pos.x - a.x) * ab.x + (pos.z - a.z) * ab.z) / (ab.x * ab.x + ab.z * ab.z), 0.0f, 1.0f);
                require(std::hypot(pos.x - a.x - ab.x * t, pos.z - a.z - ab.z * t) >= 0.5f * e.width, "a post stands on the road");
            }
        }
        const Vec3f front{-std::sin(set.yaw_radians[i]), 0.0f, std::cos(set.yaw_radians[i])};
        const Vec3f center = i <= 6 ? major.center : minor.center;
        require(front.x * (pos.x - center.x) + front.z * (pos.z - center.z) > 0.0f, "signals face the arriving traffic");
    }

    const auto mesh = run_ok("roads.to_mesh", out);
    require(mesh.metadata.at("road_mesh_junctions") == "2" && mesh.metadata.at("road_mesh_crosswalks") == "7", "junction surfaces or crosswalks missing");
    // At road level the crossing is covered once: total area of the asphalt above the centre region
    double covered = 0.0;
    const PolyMesh& m = *mesh.mesh;
    for (std::size_t t = 0; t < m.indices->size(); t += 3) {
        const Vec3f& a = (*m.positions)[(*m.indices)[t]];
        const Vec3f& b = (*m.positions)[(*m.indices)[t + 1]];
        const Vec3f& c = (*m.positions)[(*m.indices)[t + 2]];
        if (std::abs(a.y - 20.15f) > 0.01f || std::abs(b.y - 20.15f) > 0.01f || std::abs(c.y - 20.15f) > 0.01f) continue;
        const auto side = [](const Vec3f& p, const Vec3f& q) { return (q.x - p.x) * (203.1f - p.z) - (q.z - p.z) * (202.3f - p.x); };
        const float s0 = side(a, b), s1 = side(b, c), s2 = side(c, a);
        if ((s0 >= 0 && s1 >= 0 && s2 >= 0) || (s0 <= 0 && s1 <= 0 && s2 <= 0)) covered += 1.0;
    }
    require(covered == 1.0, "the middle of a crossing must be paved exactly once, got " + std::to_string(covered));

    auto ring = std::make_shared<CurveNetwork>(*in.curves);
    ring->nodes[0].is_roundabout = true;
    ring->nodes[0].roundabout_radius_m = 16.0f;
    in.curves = ring;
    const auto round = run_ok("roads.generate_intersections", in);
    const RoadJunction& r = round.curves->junctions[0];
    require(r.is_roundabout && r.roundabout_radius_m >= 16.0f, "roundabout lost");
    for (const JunctionApproach& a : r.approaches) require(a.control == JunctionControl::Yield, "roundabout entries yield");
    run_ok("roads.to_mesh", round);

    const auto bad = run("roads.to_mesh", in, {{"drive_side", std::string("middle")}});
    require(!bad.ok && bad.error.find("middle") != std::string::npos, "unknown drive side must be refused");
}

// -------------------------------------------------------------------------------------------------------------- painting

void painting_writes_zone_and_density() {
    GeometryContainer in;
    in.heightfield = make_field(101, 200.0f, [](float, float) { return 20.0f; });
    const auto zone_value = [](BuildingZone z) { return static_cast<float>(z) + 1.0f; };
    const auto once = run_ok("edit.paint_zone_mask", in, {{"strokes_json", std::string(R"([
        {"x":50,"z":50,"radius":20,"zone":"Industrial","density":0.4,"strength":0.5},
        {"x":150,"z":50,"radius":20,"zone":"park","strength":0.4},
        {"x":100,"z":150,"radius":20,"zone":"Density","density":0.6},
        {"x":50,"z":150,"radius":20,"zone":"Water","strength":0.5}])")}});
    require(layer_at(once, "zone_paint", 50, 50) == zone_value(BuildingZone::Industrial), "industrial zone not painted");
    require(layer_at(once, "zone_paint", 64, 50) == zone_value(BuildingZone::Industrial), "the whole disc carries the zone");
    require(layer_at(once, "zone_paint", 150, 50) == zone_value(BuildingZone::Park), "zone names are case-insensitive");
    require(layer_at(once, "zone_paint", 100, 100) == 0.0f && layer_at(once, "density_paint", 100, 100) == 0.0f, "unpainted cells stay at 0");
    require(layer_at(once, "zone_paint", 100, 150) == 0.0f && std::abs(layer_at(once, "density_paint", 100, 150) - 0.6f) < 1e-4f, "density brush");
    require(layer_at(once, "water_depth", 50, 150) > 1.0f, "painted water has a depth");

    const auto twice = run_ok("edit.paint_zone_mask", once, {{"strokes_json", std::string(R"([
        {"x":50,"z":50,"radius":20,"zone":"Industrial","density":0.4,"strength":0.5},
        {"x":150,"z":50,"radius":20,"zone":"Park","strength":0.4},
        {"x":100,"z":150,"radius":20,"zone":"Density","density":-0.2},
        {"x":50,"z":150,"radius":20,"zone":"Water","strength":0.5}])")}});
    require(layer_at(twice, "density_paint", 50, 50) > layer_at(once, "density_paint", 50, 50) + 0.1f, "density must accumulate");
    require(layer_at(twice, "park_mask", 150, 50) > layer_at(once, "park_mask", 150, 50) + 0.2f, "park must accumulate");
    require(layer_at(twice, "density_paint", 100, 150) < 0.5f && layer_at(twice, "density_paint", 100, 150) > 0.0f, "negative density lowers");
    require(layer_at(twice, "water_depth", 50, 150) > layer_at(once, "water_depth", 50, 150) + 1.0f, "water must accumulate");
    require(layer_at(twice, "zone_paint", 50, 50) == zone_value(BuildingZone::Industrial), "earlier zones survive");
    const auto surface = [](const GeometryContainer& g) { return layer_at(g, "height", 50, 150) + layer_at(g, "water_depth", 50, 150); };
    require(std::abs(surface(once) - 20.0f) < 0.01f && std::abs(surface(twice) - 20.0f) < 0.01f, "digging water keeps its surface level");

    const auto erased = run_ok("edit.paint_zone_mask", twice, {{"strokes_json", std::string(R"([{"x":50,"z":50,"radius":30,"zone":"Erase"}])")}});
    require(layer_at(erased, "zone_paint", 50, 50) == 0.0f && layer_at(erased, "density_paint", 50, 50) == 0.0f, "erase clears both layers");

    for (const char* strokes : {R"([{"x":50,"z":50,"zone":"Casino"}])", R"([{"x":50,"z":50,"zone":3}])"}) {
        const auto bad = run("edit.paint_zone_mask", in, {{"strokes_json", std::string(strokes)}});
        require(!bad.ok && bad.error.find("unknown zone") != std::string::npos && bad.error.find("Residential") != std::string::npos, "unknown zone must be refused");
    }
}

// --------------------------------------------------------------------------------------------------------------- foliage

float road_gap(const CurveEdge& e, const Vec3f& p) {
    float best = 1.0e9f;
    for (std::size_t k = 1; k < e.samples.size(); ++k) {
        const Vec3f a = e.samples[k - 1], ab = e.samples[k] - a;
        const float len2 = std::max(1.0e-6f, ab.x * ab.x + ab.z * ab.z);
        const float t = std::clamp(((p.x - a.x) * ab.x + (p.z - a.z) * ab.z) / len2, 0.0f, 1.0f);
        best = std::min(best, std::hypot(p.x - a.x - ab.x * t, p.z - a.z - ab.z * t));
    }
    return best - 0.5f * e.total_width();
}

GeometryContainer wooded_scene() {
    GeometryContainer in;
    in.heightfield = river_plain();
    in.curves = one_street(); // Never graded: no road_mask or road_dist layer
    auto city = std::make_shared<CityLayout>();
    BuildingSpec b;
    b.center = {120.0f, 20.0f, 300.0f};
    b.width_m = 40.0f;
    b.depth_m = 20.0f;
    b.yaw_rad = 0.6f;
    city->buildings.push_back(b);
    in.city = city;
    auto props = std::make_shared<InstanceSet>();
    props->prototypes.push_back({0u, "Lamp", "road_sign", "", 0.3f, 1.0f, 1.0f, 4u, nullptr});
    props->prototypes.push_back({1u, "OldTree", "canopy_tree", "", 3.0f, 1.0f, 1.0f, 0u, nullptr});
    props->positions = {{5.0f, 20.0f, 5.0f}, {9.0f, 20.0f, 9.0f}};
    props->prototype_ids = {0u, 1u};
    in.instances = props;
    return in;
}

void check_clearances(const GeometryContainer& in, const GeometryContainer& out, const std::string& op) {
    const InstanceSet& set = *out.instances;
    std::size_t lamps = 0, old_trees = 0, near_water = 0;
    const BuildingSpec& b = in.city->buildings[0];
    for (std::size_t i = 0; i < set.count(); ++i) {
        const Vec3f& p = set.positions[i];
        const InstancePrototype& proto = set.prototypes.at(set.prototype_ids[i]);
        require(proto.id == set.prototype_ids[i], "prototype ids must match their index");
        lamps += proto.name == "Lamp";
        old_trees += proto.name == "OldTree";
        if (proto.stratum >= 3) continue;
        const bool canopy = proto.stratum == 0;
        for (const CurveEdge& e : out.curves->edges) {
            const float setback = e.road_class == RoadClass::Path ? 0.0f : (canopy ? 4.49f : (proto.stratum == 1 ? 0.5f : 0.75f));
            require(road_gap(e, p) >= setback, op + ": " + proto.name + " too close to a road");
        }
        const float dx = p.x - b.center.x, dz = p.z - b.center.z, c = std::cos(b.yaw_rad), s = std::sin(b.yaw_rad);
        const float lx = std::abs(dx * c + dz * s) - 20.0f, lz = std::abs(-dx * s + dz * c) - 10.0f;
        const float gap = std::hypot(std::max(0.0f, lx), std::max(0.0f, lz));
        require(gap > (canopy ? 2.99f : 0.0f), op + ": " + proto.name + " too close to a building");
        const float shore = std::abs(p.z - 200.0f);
        require(shore > (canopy ? 12.5f : 11.3f), op + ": " + proto.name + " in the water");
        if (shore < 30.0f && canopy) ++near_water;
    }
    require(lamps == 1 && old_trees == 0, op + " must replace plants and keep other instances");
    require(near_water > 3, op + ": trees may grow on the banks");
}

void ecosystem_respects_obstacles() {
    const GeometryContainer in = wooded_scene();
    const auto out = run_ok("foliage.ecosystem", in);
    require(out.instances->count_by_stratum(0) > 100 && out.instances->count_by_stratum(1) > 100 && out.instances->count_by_stratum(2) > 300, "all strata must be populated");
    check_clearances(in, out, "foliage.ecosystem");
    require(out.instances->ages_years.size() == out.instances->count(), "ages column must cover every instance");
    for (std::size_t p = 0; p < 5; ++p) require(out.instances->prototypes[p].mesh != nullptr, "plants need a mesh");
}

void trees_grow_below_five_metres() {
    GeometryContainer in;
    // A coast: sea level at 0 m, land between 0 and 4 m
    auto hf = make_field(129, 400.0f, [](float x, float) { return (x - 200.0f) * 0.02f; });
    add_layer(*hf, "water_mask", [](float x, float) { return x < 200.0f ? 1.0f : 0.0f; });
    in.heightfield = hf;
    for (const char* op : {"foliage.ecosystem", "foliage.forest"}) {
        const auto out = run_ok(op, in);
        std::size_t trees = 0;
        for (std::size_t i = 0; i < out.instances->count(); ++i) {
            require(out.instances->positions[i].x >= 199.0f, std::string(op) + ": a plant grows in the sea");
            if (out.instances->prototypes[out.instances->prototype_ids[i]].stratum == 0) ++trees;
        }
        require(trees > 40, std::string(op) + ": the lowland must be wooded, got " + std::to_string(trees));
    }
}

void density_scales_with_area() {
    GeometryContainer in;
    in.heightfield = make_field(129, 2048.0f, [](float, float) { return 20.0f; });
    const auto scaled = run_ok("foliage.ecosystem", in);
    const auto fixed = run_ok("foliage.ecosystem", in, {{"scale_with_area", false}});
    const auto thin = run_ok("foliage.ecosystem", in, {{"density", 0.25}});
    require(scaled.instances->count() > 2 * fixed.instances->count(), "four times the area needs more plants");
    require(thin.instances->count() < scaled.instances->count() / 2, "density must thin the plants out");
}

double meta(const GeometryContainer& g, const std::string& key) { return std::stod(g.metadata.at(key)); }

void forest_grows_and_succeeds() {
    GeometryContainer in;
    in.heightfield = make_field(129, 400.0f, [](float, float) { return 30.0f; });
    const auto at = [&](double years) { return run_ok("foliage.forest", in, {{"years", years}, {"base_temp_c", 11.0}, {"paths", int64_t{0}}}); };
    const auto y0 = at(0.0), y30 = at(30.0), y250 = at(250.0);
    require(meta(y0, "forest_living_trees") == 0.0, "bare ground at year 0");
    require(meta(y30, "forest_living_trees") > 200.0, "seedlings settle in the first decades");
    require(meta(y250, "forest_mean_age_years") > meta(y30, "forest_mean_age_years") + 10.0, "the forest ages");

    const auto tallest = [](const GeometryContainer& g) {
        float best = 0.0f;
        for (std::size_t i = 0; i < g.instances->count(); ++i) {
            const InstancePrototype& p = g.instances->prototypes[g.instances->prototype_ids[i]];
            if (p.category != "canopy_tree") continue;
            best = std::max(best, p.mesh->compute_bounds().max_pt.y * g.instances->scale3_at(i).y);
        }
        return best;
    };
    require(tallest(y250) > 1.3f * tallest(y30) && tallest(y250) < 40.0f, "trees grow taller, within reason");

    // Pioneers give way to shade-tolerant species
    const auto share = [](const GeometryContainer& g) { return meta(g, "forest_species_birch") / std::max(1.0, meta(g, "forest_living_trees")); };
    require(share(y250) < 0.7 * share(y30), "birch must recede as the canopy closes: " + std::to_string(share(y30)) + " -> " + std::to_string(share(y250)));

    require(meta(y250, "forest_snags") > 0 && meta(y250, "forest_logs") > 0 && meta(y250, "forest_stumps") > 0, "an old forest has dead wood");
    const InstanceSet& set = *y250.instances;
    require(set.scales3.size() == set.count() && set.tilts_rad.size() == set.count() && set.ages_years.size() == set.count(), "optional columns incomplete");
    float oldest = 0.0f;
    for (std::size_t i = 0; i < set.count(); ++i) {
        const InstancePrototype& p = set.prototypes[set.prototype_ids[i]];
        require(p.mesh != nullptr, p.name + " has no mesh");
        require(set.ages_years[i] >= 0.0f && set.ages_years[i] <= 250.0f, "age outside the simulated period");
        oldest = std::max(oldest, set.ages_years[i]);
        if (p.category == "fallen_log") require(std::abs(set.tilts_rad[i].x - 1.5708f) < 0.2f, "logs lie on the ground");
        if (p.category == "canopy_tree") require(std::abs(set.tilts_rad[i].x) < 0.1f, "living trees stand up");
    }
    require(oldest > 100.0f, "the oldest trees date from the first century");
    const auto clean = run_ok("foliage.forest", in, {{"years", 250.0}, {"dead_wood", 0.0}, {"paths", int64_t{0}}});
    require(meta(clean, "forest_logs") == 0 && meta(clean, "forest_snags") == 0, "dead_wood = 0 removes it");
}

void forest_species_follow_climate() {
    GeometryContainer in;
    in.heightfield = make_field(129, 400.0f, [](float, float) { return 0.0f; });
    const auto dominant = [&](double temp, float moisture) {
        auto hf = std::make_shared<Heightfield>(*in.heightfield);
        add_layer(*hf, "moisture", [&](float, float) { return moisture; });
        GeometryContainer g;
        g.heightfield = hf;
        const auto out = run_ok("foliage.forest", g, {{"base_temp_c", temp}, {"years", 150.0}, {"paths", int64_t{0}}, {"undergrowth", 0.0}});
        std::string best;
        double most = 0.0;
        for (const char* sp : {"pine", "oak", "birch", "autumn_maple", "cypress"}) {
            const double n = meta(out, std::string("forest_species_") + sp);
            if (n > most) {
                most = n;
                best = sp;
            }
        }
        return best;
    };
    const std::string cold = dominant(1.0, 0.2f), hot = dominant(20.0, 0.15f), mild = dominant(11.0, 0.55f);
    require(cold == "pine", "cold and dry: pine expected, got " + cold);
    require(hot == "cypress", "hot and dry: cypress expected, got " + hot);
    require(mild == "oak" || mild == "autumn_maple", "mild and moist: broadleaf expected, got " + mild);

    // Altitude: pines above, broadleaves below
    GeometryContainer hill;
    hill.heightfield = make_field(129, 800.0f, [](float x, float) { return x * 0.18f; });
    const auto out = run_ok("foliage.forest", hill, {{"base_temp_c", 13.0}, {"years", 150.0}, {"paths", int64_t{0}}, {"undergrowth", 0.0}});
    double low[2] = {0, 0}, high[2] = {0, 0};
    for (std::size_t i = 0; i < out.instances->count(); ++i) {
        const InstancePrototype& p = out.instances->prototypes[out.instances->prototype_ids[i]];
        if (p.category != "canopy_tree") continue;
        const bool pine = p.name.rfind("Pine", 0) == 0;
        const float x = out.instances->positions[i].x;
        if (x < 200.0f) ++low[pine];
        if (x > 600.0f) ++high[pine];
    }
    require(high[1] / std::max(1.0, high[0] + high[1]) > 2.0 * low[1] / std::max(1.0, low[0] + low[1]), "pines must take over with altitude");
}

void forest_respects_obstacles_and_lays_paths() {
    const GeometryContainer in = wooded_scene();
    const auto out = run_ok("foliage.forest", in);
    check_clearances(in, out, "foliage.forest");
    require(meta(out, "forest_paths") >= 1.0, "a trail is expected");
    check_topology(*out.curves);
    require(connected(*out.curves), "trails must start from the road network");
    std::size_t trails = 0;
    for (const CurveEdge& e : out.curves->edges) {
        if (e.road_class != RoadClass::Path) continue;
        ++trails;
        for (const Vec3f& p : e.samples) require(std::abs(p.z - 200.0f) > 12.0f, "a trail walks through the river");
    }
    require(static_cast<double>(trails) == meta(out, "forest_paths"), "trail count");
}

// ---------------------------------------------------------------------------------------------------------- determinism

uint64_t digest_floats(uint64_t h, const float* v, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v[i], 4);
        h = (h ^ bits) * 1099511628211ull;
    }
    return h;
}

uint64_t world_digest() {
    GeometryContainer g;
    auto hf = make_field(300, 600.0f, [](float x, float z) { return 40.0f + 30.0f * std::sin(x * 0.021f) * std::cos(z * 0.017f) + 6.0f * std::sin(x * 0.13f + z * 0.09f); });
    add_layer(*hf, "flow", [](float x, float z) { return 1.0f + std::sin(x * 0.05f) * std::cos(z * 0.04f); });
    g.heightfield = hf;
    for (const char* op : {"terrain.geology_strata", "terrain.bedrock_erosion_and_waterfalls", "water.hydrology_rivers_lakes", "biome.climate_seasons",
                           "roads.generate_network", "roads.grade_terrain", "roads.generate_intersections", "foliage.ecosystem"}) {
        g = run_ok(op, g);
    }
    const auto forest = run_ok("foliage.forest", g, {{"years", 60.0}});
    uint64_t h = 1469598103934665603ull;
    std::vector<std::string> names = g.heightfield->layer_names();
    std::sort(names.begin(), names.end());
    for (const std::string& name : names) {
        const auto col = g.heightfield->layer(name);
        h = digest_floats(h, col->data(), col->size());
    }
    for (const InstanceSet* set : {g.instances.get(), forest.instances.get()}) {
        h = digest_floats(h, &set->positions[0].x, set->positions.size() * 3);
        h = digest_floats(h, set->scales.data(), set->scales.size());
        h = digest_floats(h, set->ages_years.data(), set->ages_years.size());
        h = (h ^ set->count()) * 1099511628211ull;
    }
    return h;
}

std::string g_self;

void same_result_for_any_thread_count() {
    const uint64_t mine = world_digest();
    require(mine == world_digest(), "two runs differ");
    const auto file = std::filesystem::temp_directory_path() / ("seedxel_world_digest_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".txt");
    std::filesystem::remove(file);
    const std::string threads = parallel_thread_count() == 1 ? "4" : "1";
#ifdef _WIN32
    _putenv_s("SEEDXEL_THREADS", threads.c_str());
    const std::string command = "\"\"" + g_self + "\" --digest \"" + file.string() + "\"\"";
#else
    setenv("SEEDXEL_THREADS", threads.c_str(), 1);
    const std::string command = "\"" + g_self + "\" --digest \"" + file.string() + "\"";
#endif
    require(std::system(command.c_str()) == 0, "child process failed");
    uint64_t other = 0;
    std::ifstream(file) >> other;
    std::error_code ec;
    std::filesystem::remove(file, ec);
    require(mine == other, "the result depends on the number of threads");
}

void erosion_conserves_and_shapes() {
    GeometryContainer in;
    in.heightfield = make_field(129, 256.0f, [](float x, float) { return x < 128.0f ? 60.0f : 20.0f; });
    const std::map<std::string, graph::ParamValue> talus_only{{"strata_strength", 0.0}, {"fault_uplift_m", 0.0}, {"talus_iterations", int64_t{20}}};
    const auto out = run_ok("terrain.geology_strata", in, talus_only);
    const auto before = in.heightfield->layer("height"), after = out.heightfield->layer("height");
    double sum0 = 0.0, sum1 = 0.0;
    for (std::size_t i = 0; i < before->size(); ++i) {
        sum0 += (*before)[i];
        sum1 += (*after)[i];
    }
    require(std::abs(sum1 - sum0) < 1.0e-4 * sum0, "scree must move, not appear");
    require(layer_at(out, "height", 126, 128) < 59.0f && layer_at(out, "height", 130, 128) > 21.0f, "the cliff sheds onto its foot");
    require(layer_at(out, "talus_mask", 130, 128) > 0.3f && layer_at(out, "talus_mask", 40, 128) == 0.0f, "talus mask marks the foot");

    const auto eroded = run_ok("terrain.bedrock_erosion_and_waterfalls", in);
    require(layer_at(eroded, "height", 126, 128) < 60.0f && layer_at(eroded, "height", 40, 128) == 60.0f, "erosion acts on slopes only");
    require(layer_at(eroded, "bedrock_mask", 126, 128) > layer_at(eroded, "bedrock_mask", 40, 128), "steep ground exposes the bedrock");
}

void splatmap_reports_its_file() {
    GeometryContainer in;
    in.heightfield = make_field(33, 64.0f, [](float x, float) { return x; });
    const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
    const std::string path = (std::filesystem::temp_directory_path() / ("seedxel_splat_" + std::to_string(stamp) + ".png")).string();
    const auto r = run("terrain.splatmaps", in, {{"path", path}});
    require(r.ok, r.error);
    require(r.written_files.size() == 1 && r.written_files[0] == path, "the PNG must be declared, so that a deleted one is written again");
    std::error_code ec;
    require(std::filesystem::remove(path, ec), "the PNG was not written");
}

} // namespace

int main(int argc, char** argv) {
    g_self = argv[0];
    if (argc == 3 && std::string(argv[1]) == "--digest") {
        std::ofstream(argv[2]) << world_digest();
        return 0;
    }
    return sx::test::run_cases({
        {"spline_bridges_water_and_joins_roads", spline_bridges_water_and_joins_roads},
        {"spline_ends_snap_and_classes_are_checked", spline_ends_snap_and_classes_are_checked},
        {"radial_network_bridges_rivers", radial_network_bridges_rivers},
        {"road_mesh_faces_up", road_mesh_faces_up},
        {"intersections_have_surfaces_and_signals", intersections_have_surfaces_and_signals},
        {"painting_writes_zone_and_density", painting_writes_zone_and_density},
        {"ecosystem_respects_obstacles", ecosystem_respects_obstacles},
        {"trees_grow_below_five_metres", trees_grow_below_five_metres},
        {"density_scales_with_area", density_scales_with_area},
        {"forest_grows_and_succeeds", forest_grows_and_succeeds},
        {"forest_species_follow_climate", forest_species_follow_climate},
        {"forest_respects_obstacles_and_lays_paths", forest_respects_obstacles_and_lays_paths},
        {"erosion_conserves_and_shapes", erosion_conserves_and_shapes},
        {"splatmap_reports_its_file", splatmap_reports_its_file},
        {"same_result_for_any_thread_count", same_result_for_any_thread_count},
    }, argc, argv);
}
