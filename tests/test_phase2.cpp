#include "sx/graph/digital_asset.hpp"
#include "sx/graph/tiled_world.hpp"
#include "sx/io/exchange.hpp"
#include "sx/mcp/session.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 2 TEST FAILED: " + msg);
    }
}

void test_roads_grading_and_ecological_foliage() {
    sx::mcp::Session session;
    session.init_gpu();
    session.create_world_demo_graph();

    const auto report = session.cook();
    require(report.ok, "Macro world demo cook must succeed: " + report.error);
    require(report.output.curves && !report.output.curves->empty(), "CurveNetwork must be generated");
    require(report.output.curves->edges.size() >= 10, "Road network should have >= 10 road segments");
    require(report.output.curves->intersection_count() >= 4, "Road network should contain intersections");

    const auto& hf = *report.output.heightfield;
    auto road_mask = hf.layer("road_mask");
    auto road_dist = hf.layer("road_dist");
    require(road_mask != nullptr && road_dist != nullptr, "roads.grade_terrain must generate road_mask & road_dist");

    require(report.output.instances && !report.output.instances->empty(), "InstanceSet foliage must be generated");
    const auto& inst = *report.output.instances;
    const auto trees = inst.count_by_stratum(0);
    const auto shrubs = inst.count_by_stratum(1);
    const auto ground = inst.count_by_stratum(2);
    require(trees > 50 && shrubs > 50 && ground > 100,
            "All 3 ecological strata must be populated (trees=" + std::to_string(trees) +
                ", shrubs=" + std::to_string(shrubs) + ", ground=" + std::to_string(ground) + ")");

    // Strict causal integrity check: ZERO foliage instances may spawn on paved roads!
    std::size_t road_violations = 0;
    for (std::size_t i = 0; i < inst.count(); ++i) {
        const auto& pt = inst.positions[i];
        const uint32_t gx = static_cast<uint32_t>(std::clamp(pt.x / hf.world_size_x, 0.0f, 1.0f) * static_cast<float>(hf.width - 1u));
        const uint32_t gy = static_cast<uint32_t>(std::clamp(pt.z / hf.world_size_z, 0.0f, 1.0f) * static_cast<float>(hf.height - 1u));
        if ((*road_mask)[static_cast<std::size_t>(gy) * hf.width + gx] > 0.5f) {
            ++road_violations;
        }
    }
    require(road_violations == 0, "Foliage must strictly avoid paved roads! Violations=" + std::to_string(road_violations));

    // Verify roads.to_mesh -> MeshShade GLB export!
    const auto n_rm = session.graph().add_node("roads.to_mesh", session.registry(), "RoadMesh");
    session.graph().connect(report.target_node, 0, n_rm, 0);
    const auto rm_rep = session.cook(n_rm);
    require(rm_rep.ok && rm_rep.output.mesh && rm_rep.output.mesh->triangle_count() > 50,
            "roads.to_mesh must produce valid ribbon triangles");

    const auto glb_out = (std::filesystem::temp_directory_path() / "seedxel_phase2_roads.glb").string();
    std::string err;
    require(sx::io::write_mesh_glb(glb_out, *rm_rep.output.mesh, &err), "Road GLB export failed: " + err);
    require(std::filesystem::exists(glb_out), "Road GLB file must exist");

    std::cout << "[PASS] Causal Macro World (Roads=" << report.output.curves->edges.size()
              << " edges, " << report.output.curves->intersection_count() << " intersections | Foliage="
              << inst.count() << " instances [trees=" << trees << ", shrubs=" << shrubs
              << ", ground/rocks=" << ground << "] | 0 road violations | RoadMesh="
              << rm_rep.output.mesh->triangle_count() << " tris)\n";
}

void test_digital_asset_sxa() {
    sx::mcp::Session session;
    session.init_gpu();

    sx::graph::Graph sub;
    const auto n_gen = sub.add_node("terrain.generate_gpu", session.registry(), "Gen");
    const auto n_erode = sub.add_node("terrain.erode_gpu", session.registry(), "Erode");
    sub.set_param(n_gen, "width", int64_t{128});
    sub.set_param(n_gen, "height", int64_t{128});
    sub.connect(n_gen, 0, n_erode, 0);
    sub.set_output_node(n_erode);

    sx::graph::DigitalAsset asset;
    asset.name = "alpine_basin";
    asset.version = "1.0.0";
    asset.description = "Reusable GPU eroded alpine terrain Digital Asset";
    asset.internal_graph = std::move(sub);
    asset.exposed_params = {
        {"seed", "Terrain Seed", "Seed for the alpine basin", n_gen, "seed", int64_t{100}},
        {"amplitude", "Peak Height (m)", "Elevation scale", n_gen, "amplitude", 180.0},
    };

    const auto sxa_path = (std::filesystem::temp_directory_path() / "alpine_basin.sxa").string();
    std::string err;
    require(sx::graph::save_digital_asset(sxa_path, asset, &err), "save_digital_asset failed: " + err);

    sx::graph::DigitalAsset loaded;
    require(sx::graph::load_digital_asset(sxa_path, session.registry(), loaded, &err),
            "load_digital_asset failed: " + err);

    const std::string op_type = sx::graph::register_digital_asset(session.registry_mut(), std::move(loaded));
    require(op_type == "asset.alpine_basin", "Unexpected registered digital asset operator name");

    const auto n_inst = session.graph().add_node(op_type, session.registry(), "MyAlpine");
    session.graph().set_param(n_inst, "seed", int64_t{4242});
    session.graph().set_param(n_inst, "amplitude", 240.0);
    const auto rep = session.cook(n_inst);
    require(rep.ok && rep.output.heightfield && !rep.output.heightfield->empty(),
            "DigitalAsset node cook failed: " + rep.error);

    std::cout << "[PASS] Digital Asset (.sxa) save -> load -> dynamic operator '" << op_type
              << "' cooked cleanly (GPU=" << (rep.profiles[0].used_gpu ? "YES" : "CPU") << ")\n";
}

void test_seamless_tiled_world() {
    sx::mcp::Session session;
    session.init_gpu();

    sx::graph::Graph tmpl;
    const auto n_gen = tmpl.add_node("terrain.generate_gpu", session.registry(), "BaseTile");
    const auto n_erode = tmpl.add_node("terrain.erode_gpu", session.registry(), "ErodeTile");
    tmpl.set_param(n_erode, "thermal_iterations", int64_t{10});
    tmpl.set_param(n_erode, "hydraulic_iterations", int64_t{10});
    tmpl.connect(n_gen, 0, n_erode, 0);
    tmpl.set_output_node(n_erode);

    sx::graph::TiledWorldConfig cfg;
    cfg.tiles_x = 2;
    cfg.tiles_y = 2;
    cfg.tile_resolution = 128;
    cfg.halo_cells = 16;
    cfg.tile_world_size_m = 1024.0f;
    cfg.output_dir = (std::filesystem::temp_directory_path() / "seedxel_phase2_tiled").string();
    cfg.export_exr = true;

    const auto rep = sx::graph::execute_tiled_world(tmpl, session.registry(), session.eval_context(), cfg);
    require(rep.ok, "Tiled world cook failed: " + rep.error);
    require(rep.tiles.size() == 4, "Expected 4 tiles (2x2)");
    require(std::filesystem::exists(rep.manifest_path), "world_tiles.json manifest must exist");
    require(rep.max_border_seam_error < 0.05f,
            "Tile border seam error too high: " + std::to_string(rep.max_border_seam_error));

    std::cout << "[PASS] Seamless 2x2 Tiled World (2 km x 2 km, 16-cell halo crop): max border seam error = "
              << rep.max_border_seam_error << " m (" << rep.total_ms << " ms)\n";
}

} // namespace

int main() {
    try {
        test_roads_grading_and_ecological_foliage();
        test_digital_asset_sxa();
        test_seamless_tiled_world();
        std::cout << "ALL PHASE 2 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
