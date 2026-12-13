#include "sx/mcp/session.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 4 TEST FAILED: " + msg);
    }
}

void test_game_segmentation_ue5_package_and_pcg_hlsl() {
    sx::mcp::Session session;
    session.init_gpu();
    session.create_city_demo_graph();

    const auto city_out = session.graph().output_node();
    const auto n_seg = session.graph().add_node("game.segment_world", session.registry(), "SegmentWorld");
    const auto n_exp = session.graph().add_node("game.export_ue5_package", session.registry(), "ExportUE5");
    const auto n_pcg = session.graph().add_node("unreal.export_pcg", session.registry(), "ExportPCG");

    const auto pkg_dir = std::filesystem::temp_directory_path() / "seedxel_phase4_ue5_pkg";
    const auto pcg_dir = std::filesystem::temp_directory_path() / "seedxel_phase4_ue5_pcg";
    std::error_code ec;
    std::filesystem::remove_all(pkg_dir, ec);
    std::filesystem::remove_all(pcg_dir, ec);

    session.graph().set_param(n_exp, "output_dir", pkg_dir.string());
    session.graph().set_param(n_pcg, "output_dir", pcg_dir.string());
    session.graph().set_param(n_pcg, "transpile_slang_to_hlsl", true);

    session.graph().connect(city_out, 0, n_seg, 0);
    session.graph().connect(n_seg, 0, n_exp, 0);
    session.graph().connect(n_exp, 0, n_pcg, 0);
    session.graph().set_output_node(n_pcg);

    const auto rep = session.cook();
    require(rep.ok, "Phase 4 segmentation + UE5 + PCG cook failed: " + rep.error);

    // 1. Validate L0..L4 segmentation + simplified colliders + per-building interior cells
    require(rep.output.game_package && !rep.output.game_package->empty(), "GameWorldPackage must be generated");
    const auto& pkg = *rep.output.game_package;
    require(pkg.total_buildings >= 15, "Expected >= 15 segmented buildings");
    require(pkg.simplified_colliders.size() == pkg.total_buildings,
            "Every building must have a simplified merged box collider");
    require(pkg.total_interior_cells == pkg.total_buildings,
            "Every building must have an isolated L3_Interior streaming cell");
    require(pkg.cells.size() > pkg.total_interior_cells + 5,
            "Expected L0, L1, L2, L3, and L4 streaming cells");

    // 2. Validate UE 5.5+ package directory & JSON files
    const auto manifest_path = pkg_dir / "seedxel_world.sxworld.json";
    require(std::filesystem::exists(manifest_path), "seedxel_world.sxworld.json must exist");
    require(std::filesystem::exists(pkg_dir / "landscape/height.exr"), "landscape/height.exr must exist");
    require(std::filesystem::exists(pkg_dir / "landscape/leaf_density.exr"), "landscape/leaf_density.exr must exist");
    require(std::filesystem::exists(pkg_dir / "buildings/buildings_exterior_L1.json"), "Exterior L1 buildings JSON must exist");
    require(std::filesystem::exists(pkg_dir / "buildings/buildings_interior_L3.json"), "Interior L3 buildings JSON must exist");
    require(std::filesystem::exists(pkg_dir / "foliage/hism_L1_canopy.json"), "HISM L1 canopy JSON must exist");
    require(std::filesystem::exists(pkg_dir / "foliage/hism_L2_near.json"), "HISM L2 near JSON must exist");
    require(std::filesystem::exists(pkg_dir / "navigation/zonegraph_nav.json"), "ZoneGraph nav JSON must exist");

    nlohmann::json manifest;
    std::ifstream(manifest_path) >> manifest;
    require(manifest.at("schema") == "seedxel.ue5_package.v1", "Unexpected UE5 manifest schema");

    // 3. Validate optional PCG JSON + real Slang -> HLSL transpilation!
    const auto pcg_json = pcg_dir / "PCG_SeedxelMicroScatter.sxpcg.json";
    const auto pcg_hlsl = pcg_dir / "PCG_SeedxelMicroScatter_kernel.hlsl";
    require(std::filesystem::exists(pcg_json), "PCG spec JSON must exist");
    require(std::filesystem::exists(pcg_hlsl), "Transpiled Slang->HLSL kernel must exist");
    std::ifstream hin(pcg_hlsl);
    const std::string hlsl_code((std::istreambuf_iterator<char>(hin)), std::istreambuf_iterator<char>());
    require(hlsl_code.find("computeMain") != std::string::npos, "Transpiled HLSL must contain computeMain entry point");

    std::cout << "[PASS] Game Segmentation (L0..L4=" << pkg.cells.size() << " cells, "
              << pkg.total_interior_cells << " portal interiors, "
              << pkg.simplified_colliders.size() << " simplified colliders, maxVRAM="
              << pkg.max_cell_vram_mb << " MB) + UE 5.5+ Package + Slang->HLSL PCG ("
              << hlsl_code.size() << " bytes HLSL)\n";
}

void test_mit_unreal_plugin_isolation() {
    const std::filesystem::path plugin_dir = std::filesystem::path(SEEDXEL_SOURCE_DIR) / "integrations/unreal_plugin/SeedxelUE";
    require(std::filesystem::exists(plugin_dir / "SeedxelUE.uplugin"), "SeedxelUE.uplugin must exist");
    require(std::filesystem::exists(std::filesystem::path(SEEDXEL_SOURCE_DIR) / "integrations/unreal_plugin/LICENSE"),
            "MIT LICENSE must exist for Unreal plugin");

    // Verify ZERO GPL Seedxel C++ headers (#include "sx/...") are referenced anywhere in the MIT plugin!
    for (const auto& entry : std::filesystem::recursive_directory_iterator(plugin_dir)) {
        if (!entry.is_regular_file()) continue;
        const auto ext = entry.path().extension().string();
        if (ext != ".h" && ext != ".cpp" && ext != ".cs") continue;
        std::ifstream in(entry.path());
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        require(text.find("#include \"sx/") == std::string::npos && text.find("#include <sx/") == std::string::npos,
                "MIT Unreal plugin must NEVER include GPL Seedxel headers: " + entry.path().string());
    }

    std::cout << "[PASS] MIT SeedxelUE Plugin Isolation verified (UE 5.5+, zero GPL header/lib dependencies)\n";
}

} // namespace

int main() {
    try {
        test_game_segmentation_ue5_package_and_pcg_hlsl();
        test_mit_unreal_plugin_isolation();
        std::cout << "ALL PHASE 4 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
