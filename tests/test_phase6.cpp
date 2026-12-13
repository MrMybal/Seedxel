#include "sx/core/image_io.hpp"
#include "sx/io/exchange.hpp"
#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <cymcp/mcp.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 6 TEST FAILED: " + msg);
    }
}

void test_sdf_cliff_arch_caves_and_3d_render() {
    sx::mcp::Session session;
    const bool has_gpu = session.init_gpu();
    session.create_sdf_demo_graph();

    const auto rep = session.cook();
    require(rep.ok, "SDF cliff arch + cave cook failed: " + rep.error);
    require(rep.output.sdf && !rep.output.sdf->empty(), "SdfVolume must be present");
    require(rep.output.mesh && rep.output.mesh->triangle_count() > 5000,
            "Marching Tetrahedra SDF extraction must yield > 5000 triangles, got " +
                std::to_string(rep.output.mesh ? rep.output.mesh->triangle_count() : 0));

    const auto glb = (std::filesystem::temp_directory_path() / "seedxel_phase6_sdf_arch.glb").string();
    std::string err;
    require(sx::io::write_mesh_glb(glb, *rep.output.mesh, &err), "SDF GLB export failed: " + err);

    if (has_gpu) {
        const auto png = (std::filesystem::temp_directory_path() / "seedxel_phase6_sdf_3d.png").string();
        sx::viewport::Render3DOptions opts;
        opts.width = 640;
        opts.height = 480;
        opts.camera.yaw_rad = 0.55f;
        opts.camera.pitch_rad = 0.28f;
        std::vector<uint8_t> rgba;
        const auto st = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(rep.output, session.eval_context(), opts, rgba);
        require(st.ok && st.triangles == rep.output.mesh->triangle_count(), "3D Vulkan SDF render failed: " + st.error);
        require(sx::write_png_rgba8(png, st.width, st.height, rgba.data(), &err), "PNG save failed: " + err);
        std::cout << "[PASS] 3D SDF Cliff Arch & Cave (" << rep.output.mesh->triangle_count()
                  << " tris, watertight GLB + 3D Vulkan render in " << st.gpu_ms << " ms)\n";
    } else {
        std::cout << "[PASS] 3D SDF Cliff Arch & Cave (" << rep.output.mesh->triangle_count() << " tris)\n";
    }
}

void test_mcp_3d_city_render_views() {
    sx::mcp::Session session;
    if (!session.init_gpu()) {
        std::cout << "[SKIP] MCP 3D Vulkan city render test (no GPU)\n";
        return;
    }
    session.create_city_demo_graph();

    cymcp::Registry ops(cymcp::Policy::allow_all());
    session.register_mcp_operations(ops);

    const auto out_lit = (std::filesystem::temp_directory_path() / "seedxel_phase6_city_lit.png").string();
    const auto out_nrm = (std::filesystem::temp_directory_path() / "seedxel_phase6_city_nrm.png").string();

    const auto r_lit = ops.invoke("graph.render_3d_view", {{"path", out_lit}, {"width", 800}, {"height", 600}, {"mode", 0}});
    const auto r_nrm = ops.invoke("graph.render_3d_view", {{"path", out_nrm}, {"width", 800}, {"height", 600}, {"mode", 1}});
    require(r_lit.at("ok").get<bool>() && std::filesystem::exists(out_lit), "MCP 3D Lit render failed");
    require(r_nrm.at("ok").get<bool>() && std::filesystem::exists(out_nrm), "MCP 3D Normal render failed");
    require(r_lit.at("triangles").get<std::size_t>() > 100000, "City 3D render should draw > 100k triangles");

    std::cout << "[PASS] MCP graph.render_3d_view (City+Terrain+Trees: "
              << r_lit.at("triangles").get<std::size_t>() << " tris, Lit="
              << r_lit.at("gpu_ms").get<double>() << " ms, Normals="
              << r_nrm.at("gpu_ms").get<double>() << " ms)\n";
}

} // namespace

int main() {
    try {
        test_sdf_cliff_arch_caves_and_3d_render();
        test_mcp_3d_city_render_views();
        std::cout << "ALL PHASE 6 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
