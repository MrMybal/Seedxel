#include "sx/core/image_io.hpp"
#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 9 TEST FAILED: " + msg);
    }
}

void test_generalist_sops_extrude_lod_copy_catenary_sweep() {
    sx::mcp::Session session;
    session.init_gpu();

    // 1. mesh.primitive (sphere) -> mesh.extrude -> mesh.uv_box -> mesh.decimate_lod
    const auto n_box = session.graph().add_node("mesh.primitive", session.registry(), "Sphere");
    session.graph().set_param(n_box, "shape", std::string("sphere"));
    session.graph().set_param(n_box, "segments", int64_t{24});
    const auto n_ext = session.graph().add_node("mesh.extrude", session.registry(), "Extrude");
    const auto n_uv  = session.graph().add_node("mesh.uv_box", session.registry(), "BoxUV");
    const auto n_lod = session.graph().add_node("mesh.decimate_lod", session.registry(), "LOD1");
    session.graph().set_param(n_lod, "cell_size_m", 0.55);
    session.graph().connect(n_box, 0, n_ext, 0);
    session.graph().connect(n_ext, 0, n_uv, 0);
    session.graph().connect(n_uv, 0, n_lod, 0);

    const auto ext_rep = session.cook(n_ext);
    const auto lod_rep = session.cook(n_lod);
    require(ext_rep.ok && lod_rep.ok, "SOP mesh pipeline failed");
    require(ext_rep.output.mesh->triangle_count() > 60u, "Extruded box must expand triangles");
    require(lod_rep.output.mesh->triangle_count() < ext_rep.output.mesh->triangle_count(), "LOD decimation must reduce tris");

    // 2. foliage.generate_tree + geo.copy_to_points
    const auto n_tree = session.graph().add_node("foliage.generate_tree", session.registry(), "ProcTree");
    const auto n_ter  = session.graph().add_node("terrain.generate_gpu", session.registry(), "Hill");
    session.graph().set_param(n_ter, "width", int64_t{128});
    session.graph().set_param(n_ter, "height", int64_t{128});
    const auto n_scat = session.graph().add_node("scatter.points", session.registry(), "Points");
    session.graph().set_param(n_scat, "count", int64_t{25});
    const auto n_copy = session.graph().add_node("geo.copy_to_points", session.registry(), "CopyTrees");
    session.graph().connect(n_ter, 0, n_scat, 0);
    session.graph().connect(n_tree, 0, n_copy, 0);
    session.graph().connect(n_scat, 0, n_copy, 1);

    const auto tree_rep = session.cook(n_tree);
    const auto copy_rep = session.cook(n_copy);
    require(tree_rep.ok && copy_rep.ok, "Procedural tree / Copy-to-Points failed");
    require(tree_rep.output.mesh->triangle_count() > 200u, "Procedural 3D tree should have >200 tris");
    require(copy_rep.output.mesh->triangle_count() >= tree_rep.output.mesh->triangle_count() * 20u,
            "Copy-to-Points must stamp tree onto scattered points");

    // 3. City -> geo.for_each_building (CGA pitched roofs/balconies/chimneys) + foliage.ivy_climb + curve.catenary -> curve.sweep
    sx::mcp::Session cs;
    cs.init_gpu();
    cs.create_city_demo_graph();
    const auto city_out = cs.graph().output_node();
    const auto n_cga = cs.graph().add_node("geo.for_each_building", cs.registry(), "CGAArch");
    const auto n_ivy = cs.graph().add_node("foliage.ivy_climb", cs.registry(), "Ivy");
    const auto n_cat = cs.graph().add_node("curve.catenary", cs.registry(), "PowerWires");
    const auto n_swp = cs.graph().add_node("curve.sweep", cs.registry(), "WireMesh");
    cs.graph().connect(city_out, 0, n_cga, 0);
    cs.graph().connect(city_out, 0, n_ivy, 0);
    cs.graph().connect(city_out, 0, n_cat, 0);
    cs.graph().connect(n_cat, 0, n_swp, 0);

    const auto cga_rep = cs.cook(n_cga);
    const auto ivy_rep = cs.cook(n_ivy);
    const auto swp_rep = cs.cook(n_swp);
    require(cga_rep.ok && ivy_rep.ok && swp_rep.ok, "City SOPs (CGA/Ivy/Catenary+Sweep) failed");
    require(std::stoull(cga_rep.output.metadata.at("cga_pitched_roofs")) > 10u, "Expected pitched roofs");
    require(std::stoull(ivy_rep.output.metadata.at("ivy_vines_grown")) > 50u, "Expected climbing ivy vines");
    require(swp_rep.output.mesh && swp_rep.output.mesh->triangle_count() > 500u, "Swept catenary cables must yield mesh");

    std::cout << "[PASS] Generalist SOPs: Extrude (" << ext_rep.output.mesh->triangle_count() << " -> LOD "
              << lod_rep.output.mesh->triangle_count() << " tris), ProcTree (" << tree_rep.output.mesh->triangle_count()
              << " tris), CopyToPoints (" << copy_rep.output.mesh->triangle_count() << " tris), CGA Roofs ("
              << cga_rep.output.metadata.at("cga_pitched_roofs") << "), Ivy (" << ivy_rep.output.metadata.at("ivy_vines_grown")
              << " vines), Catenary Sweep (" << swp_rep.output.mesh->triangle_count() << " tris)\n";
}

void test_hydrology_biomes_splatmaps_and_3d_render() {
    sx::mcp::Session session;
    const bool has_gpu = session.init_gpu();

    const auto n_t = session.graph().add_node("terrain.generate_gpu", session.registry(), "Alpine");
    session.graph().set_param(n_t, "width", int64_t{256});
    session.graph().set_param(n_t, "height", int64_t{256});
    session.graph().set_param(n_t, "amplitude", 180.0);
    const auto n_e = session.graph().add_node("terrain.erode_gpu", session.registry(), "Erode");
    const auto n_m = session.graph().add_node("terrain.masks_gpu", session.registry(), "Masks");
    const auto n_w = session.graph().add_node("water.hydrology_rivers_lakes", session.registry(), "Hydrology");
    const auto n_b = session.graph().add_node("biome.climate_seasons", session.registry(), "WinterBiome");
    const auto splat_path = (std::filesystem::temp_directory_path() / "seedxel_phase9_splatmap.png").string();
    const auto n_s = session.graph().add_node("terrain.splatmaps", session.registry(), "UE5Splatmap");
    session.graph().set_param(n_s, "path", splat_path);

    session.graph().connect(n_t, 0, n_e, 0);
    session.graph().connect(n_e, 0, n_m, 0);
    session.graph().connect(n_m, 0, n_w, 0);
    session.graph().connect(n_w, 0, n_b, 0);
    session.graph().connect(n_b, 0, n_s, 0);
    session.graph().set_output_node(n_s);

    const auto rep = session.cook();
    require(rep.ok, "Hydrology/Biome/Splatmap cook failed: " + rep.error);
    require(rep.output.heightfield->layer("water_mask") != nullptr, "Missing water_mask");
    require(rep.output.heightfield->layer("moisture") != nullptr, "Missing moisture");
    require(rep.output.heightfield->layer("snow_mask") != nullptr, "Missing snow_mask");
    require(rep.output.heightfield->layer("weathering_moss") != nullptr, "Missing weathering_moss");
    require(std::filesystem::exists(splat_path), "Splatmap PNG not written");

    if (has_gpu) {
        sx::viewport::Render3DOptions opts;
        opts.width = 1024;
        opts.height = 768;
        opts.enable_shadows = true;
        opts.camera.yaw_rad = 0.72f;
        opts.camera.pitch_rad = 0.45f;
        std::vector<uint8_t> rgba;
        const auto st = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(rep.output, session.eval_context(), opts, rgba);
        require(st.ok, "Hydrology 3D render failed: " + st.error);
        const auto out_png = "phase9_hydrology_winter_3d.png";
        std::string err;
        require(sx::write_png_rgba8(out_png, st.width, st.height, rgba.data(), &err), "PNG save failed: " + err);
    }

    std::cout << "[PASS] Hydrology (rivers=" << rep.output.metadata.at("hydrology_river_cells")
              << " cells, lakes=" << rep.output.metadata.at("hydrology_lake_cells")
              << " cells) + Winter Biome (snow=" << rep.output.metadata.at("biome_snow_coverage")
              << ") + UE5 RGBA Splatmap!\n";
}

} // namespace

int main() {
    try {
        test_generalist_sops_extrude_lod_copy_catenary_sweep();
        test_hydrology_biomes_splatmaps_and_3d_render();
        std::cout << "ALL PHASE 9 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
