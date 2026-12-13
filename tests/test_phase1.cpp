#include "sx/core/image_io.hpp"
#include "sx/io/exchange.hpp"
#include "sx/mcp/session.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 1 TEST FAILED: " + msg);
    }
}

void test_zero_pcie_vram_chain() {
    sx::mcp::Session session;
    if (!session.init_gpu()) {
        std::cout << "[SKIP] Zero-PCIe VRAM chain test (no Vulkan GPU)\n";
        return;
    }

    auto& g = session.graph();
    const auto& reg = session.registry();
    const auto n_gen = g.add_node("terrain.generate_gpu", reg, "Gen");
    const auto n_erode = g.add_node("terrain.erode_gpu", reg, "Erode");
    const auto n_masks = g.add_node("terrain.masks_gpu", reg, "Masks");
    const auto n_wrangle = g.add_node("slang.wrangle_heightfield", reg, "Wrangle");
    g.set_param(n_wrangle, "param0", 1.15);
    g.set_param(n_wrangle, "param1", 5.0);

    g.connect(n_gen, 0, n_erode, 0);
    g.connect(n_erode, 0, n_masks, 0);
    g.connect(n_masks, 0, n_wrangle, 0);
    g.set_output_node(n_wrangle);

    const auto report = session.cook();
    require(report.ok, "4-node GPU VRAM chain must succeed: " + report.error);
    require(report.profiles.size() == 4, "Expected 4 profiled nodes");
    require(report.total_pcie_upload_bytes == 0,
            "Expected 0 PCIe upload bytes across pure GPU chain, got " + std::to_string(report.total_pcie_upload_bytes));
    require(report.total_pcie_download_bytes == 0,
            "Expected 0 PCIe download bytes across pure GPU chain, got " + std::to_string(report.total_pcie_download_bytes));

    for (const auto& p : report.profiles) {
        require(p.used_gpu, "Node " + p.node_type + " must execute on Vulkan GPU");
        require(p.pcie_upload_bytes == 0 && p.pcie_download_bytes == 0,
                "Node " + p.node_type + " must have 0 PCIe transfers");
    }

    const auto& hf = *report.output.heightfield;
    require(hf.hybrid_layer("height")->has_gpu() && !hf.hybrid_layer("height")->has_cpu(),
            "Final height layer must remain GPU-only until CPU explicitly requests it");
    require(hf.hybrid_layer("flow")->has_gpu(), "Flow layer must exist in VRAM");
    require(hf.hybrid_layer("slope")->has_gpu(), "Slope layer must exist in VRAM");
    require(hf.hybrid_layer("curvature")->has_gpu(), "Curvature layer must exist in VRAM");

    // Trigger lazy readback for verification and validate physical mask ranges.
    uint64_t dl_bytes = 0;
    auto slope_cpu = sx::graph::resolve_heightfield_cpu(hf, "slope", session.eval_context(), &dl_bytes);
    require(slope_cpu && dl_bytes == 512u * 512u * sizeof(float), "Lazy CPU readback must download exactly 1MB");
    const auto slope_stats = hf.compute_stats("slope");
    require(slope_stats.min_value >= 0.0f && slope_stats.max_value <= 1.001f && slope_stats.max_value > 0.05f,
            "Slope mask values out of expected physical [0, 1] range");

    std::cout << "[PASS] 4-node GPU VRAM chain (Gen->Erode->Masks->SlangWrangle): 0 bytes PCIe! "
              << "Erode GPU=" << report.profiles[1].gpu_ms << " ms, Masks GPU=" << report.profiles[2].gpu_ms << " ms\n";
}

void test_shaderixel_exr_roundtrip_and_hot_reload() {
    const auto tmp = std::filesystem::temp_directory_path() / "seedxel_phase1_exr_test.exr";
    const uint32_t w = 64, h = 64;
    std::vector<float> src(w * h);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            src[y * w + x] = static_cast<float>(x) * 0.5f + static_cast<float>(y) * 1.25f;
        }
    }

    std::string err;
    require(sx::io::write_exr_f32(tmp.string(), w, h, src.data(), &err), "write_exr_f32 failed: " + err);

    sx::mcp::Session session;
    const auto n_imp = session.graph().add_node("io.import_heightfield", session.registry(), "FromShaderixel");
    session.graph().set_param(n_imp, "path", tmp.string());
    session.graph().set_output_node(n_imp);

    const auto r1 = session.cook();
    require(r1.ok, "io.import_heightfield failed: " + r1.error);
    auto col1 = r1.output.heightfield->layer("height");
    require(col1 && col1->size() == src.size(), "Imported EXR size mismatch");
    for (std::size_t i = 0; i < src.size(); ++i) {
        require(std::abs((*col1)[i] - src[i]) < 1e-5f, "32-bit float EXR round-trip mismatch");
    }

    // Second cook without modifying file: must be a cache hit.
    const auto r2 = session.cook();
    require(r2.ok && r2.profiles[0].cache_hit, "Unmodified EXR import must hit cache");

    // Simulate Shaderixel saving a modified heightfield (change size/mtime).
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    std::vector<float> src2(128 * 128, 42.5f);
    require(sx::io::write_exr_f32(tmp.string(), 128, 128, src2.data(), &err), "Second write_exr_f32 failed: " + err);

    const auto r3 = session.cook();
    require(r3.ok && !r3.profiles[0].cache_hit, "Modified EXR file must automatically invalidate cache (hot-reload)");
    require(r3.output.heightfield->width == 128 && r3.output.heightfield->height == 128, "Hot-reloaded EXR dims mismatch");

    std::cout << "[PASS] Shaderixel 32-bit float OpenEXR round-trip & automatic hot-reload!\n";
}

void test_meshshade_glb_and_modular_kit() {
    const auto dir = std::filesystem::temp_directory_path() / "seedxel_phase1_kit";
    std::filesystem::create_directories(dir);
    const auto glb_path = dir / "wall_module_4m.glb";
    const auto kit_path = dir / "city_pack.sxkit.json";

    sx::mcp::Session session;
    session.init_gpu();
    const auto n_gen = session.graph().add_node("terrain.generate_gpu", session.registry(), "Tile");
    session.graph().set_param(n_gen, "width", int64_t{32});
    session.graph().set_param(n_gen, "height", int64_t{32});
    const auto n_exp = session.graph().add_node("io.export_mesh_glb", session.registry(), "ToMeshShade");
    session.graph().set_param(n_exp, "path", glb_path.string());
    session.graph().set_param(n_exp, "heightfield_stride", int64_t{1});
    session.graph().connect(n_gen, 0, n_exp, 0);
    session.graph().set_output_node(n_exp);

    const auto rexp = session.cook();
    require(rexp.ok, "GLB export failed: " + rexp.error);
    require(std::filesystem::exists(glb_path), "Exported GLB must exist on disk");

    // Build a ModularKit manifest (.sxkit.json) referencing the GLB piece and load via DAG operator!
    sx::ModularKit kit;
    kit.name = "TestCityKit";
    kit.base_grid_unit = 4.0f;
    kit.floor_height = 3.0f;
    sx::ModularPieceDef piece;
    piece.id = "wall_window_a";
    piece.glb_path = "wall_module_4m.glb";
    piece.grid_size = {4.0f, 3.0f, 0.4f};
    piece.tags = {"facade", "residential", "mid_floor"};
    piece.sockets = {{"left", "WallLeft", {0.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}},
                     {"right", "WallRight", {4.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}};
    kit.pieces.push_back(piece);

    std::string err;
    require(sx::io::save_modular_kit(kit_path.string(), kit, &err), "save_modular_kit failed: " + err);

    const auto n_kit = session.graph().add_node("io.load_modular_kit", session.registry(), "CityKit");
    session.graph().set_param(n_kit, "path", kit_path.string());
    const auto rkit = session.cook(n_kit);
    require(rkit.ok, "io.load_modular_kit failed: " + rkit.error);
    require(rkit.output.modular_kit && rkit.output.modular_kit->pieces.size() == 1, "Expected 1 modular piece");
    const auto& loaded_piece = rkit.output.modular_kit->pieces[0];
    require(loaded_piece.loaded_mesh && loaded_piece.loaded_mesh->vertex_count() == 32u * 32u,
            "Loaded GLB vertex count mismatch");
    require(loaded_piece.loaded_mesh->triangle_count() == 31u * 31u * 2u,
            "Loaded GLB triangle count mismatch");
    require(loaded_piece.sockets.size() == 2, "Loaded sockets mismatch");

    std::cout << "[PASS] MeshShade GLB 2.0 round-trip & Modular Asset Kit (.sxkit.json) loaded ("
              << loaded_piece.loaded_mesh->triangle_count() << " tris, "
              << loaded_piece.sockets.size() << " sockets)\n";
}

} // namespace

int main() {
    try {
        test_zero_pcie_vram_chain();
        test_shaderixel_exr_roundtrip_and_hot_reload();
        test_meshshade_glb_and_modular_kit();
        std::cout << "ALL PHASE 1 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
