#include "sx/core/image_io.hpp"
#include "sx/mcp/session.hpp"

#include <cymcp/mcp.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

void test_dag_caching_and_serialization() {
    sx::mcp::Session session;
    session.init_gpu();
    session.create_demo_graph();

    const auto r1 = session.cook();
    require(r1.ok, "Initial cook must succeed: " + r1.error);
    require(r1.profiles.size() == 4, "Demo graph must execute 4 nodes");
    require(!r1.profiles[0].cache_hit, "First cook must not be a cache hit");
    require(r1.output.heightfield && !r1.output.heightfield->empty(), "Heightfield output must be present");
    require(r1.output.points && r1.output.points->count() > 0, "Scattered point cloud must be non-empty");

    // Second cook without changes: 100% cache hit.
    const auto r2 = session.cook();
    require(r2.ok, "Second cook must succeed");
    for (const auto& p : r2.profiles) {
        require(p.cache_hit, "Expected cache hit on unchanged node " + p.node_type);
    }

    // Mutate downstream scatter node: upstream terrain, erode & masks must stay cached!
    const auto out_id = session.graph().output_node();
    session.graph().set_param(out_id, "seed", int64_t{999});
    const auto r3 = session.cook();
    require(r3.ok, "Partial recook must succeed");
    require(r3.profiles[0].cache_hit, "Terrain node must remain cached when only scatter changes");
    require(r3.profiles[1].cache_hit, "Erode node must remain cached when only scatter changes");
    require(r3.profiles[2].cache_hit, "Masks node must remain cached when only scatter changes");
    require(!r3.profiles[3].cache_hit, "Scatter node must recook after seed change");

    // JSON round-trip test.
    const auto j = session.graph().to_json();
    sx::graph::Graph restored;
    std::string err;
    require(sx::graph::Graph::from_json(j, session.registry(), restored, &err),
            "Graph JSON round-trip failed: " + err);
    require(restored.nodes().size() == 4, "Restored graph must preserve 4 nodes");
    require(restored.links().size() == 3, "Restored graph must preserve 3 links");

    std::cout << "[PASS] DAG caching, partial recook & JSON round-trip (GPU="
              << (r1.profiles[0].used_gpu ? "YES" : "CPU-fallback")
              << ", points=" << r1.output.points->count() << ")\n";
}

void test_slang_runtime_wrangle_and_preview() {
    sx::mcp::Session session;
    const bool has_gpu = session.init_gpu();
    if (!has_gpu) {
        std::cout << "[SKIP] Slang GPU runtime wrangle test (no Vulkan GPU available: "
                  << session.gpu().info().init_error << ")\n";
        return;
    }

    const auto n_terrain = session.graph().add_node("terrain.generate_gpu", session.registry(), "Base");
    session.graph().set_param(n_terrain, "width", int64_t{256});
    session.graph().set_param(n_terrain, "height", int64_t{256});

    const auto n_wrangle = session.graph().add_node("slang.wrangle_heightfield", session.registry(), "Boost");
    session.graph().set_param(n_wrangle, "param0", 2.0);
    session.graph().set_param(n_wrangle, "param1", 10.0);
    session.graph().connect(n_terrain, 0, n_wrangle, 0);
    session.graph().set_output_node(n_wrangle);

    const auto r_base = session.cook(n_terrain);
    const auto r_wrangle = session.cook(n_wrangle);
    require(r_base.ok && r_wrangle.ok, "Terrain and Slang wrangle must succeed: " + r_wrangle.error);
    require(r_base.profiles[0].used_gpu, "Terrain should execute on Vulkan GPU");
    require(r_wrangle.profiles.back().used_gpu, "Slang wrangle must execute on Vulkan GPU");

    require(sx::graph::resolve_heightfield_cpu(*r_base.output.heightfield, "height", session.eval_context()) != nullptr,
            "Lazy CPU download of base heightfield failed");
    require(sx::graph::resolve_heightfield_cpu(*r_wrangle.output.heightfield, "height", session.eval_context()) != nullptr,
            "Lazy CPU download of wrangled heightfield failed");
    const auto s0 = r_base.output.heightfield->compute_stats("height");
    const auto s1 = r_wrangle.output.heightfield->compute_stats("height");
    require(std::abs(s1.mean_value - (s0.mean_value * 2.0 + 10.0)) < 1e-2,
            "Slang wrangle math verification failed");

    const auto out_png = (std::filesystem::temp_directory_path() / "seedxel_phase0_test_preview.png").string();
    uint32_t w = 0, h = 0;
    std::vector<uint8_t> rgba;
    bool used_gpu = false;
    double gpu_ms = 0.0;
    std::string err;
    require(sx::graph::render_geometry_preview_rgba8(
                r_wrangle.output, session.eval_context(), w, h, rgba, &used_gpu, &gpu_ms, &err),
            "Preview render failed: " + err);
    require(used_gpu, "Preview render should run on Vulkan GPU");
    require(sx::write_png_rgba8(out_png, w, h, rgba.data(), &err), "PNG export failed: " + err);
    require(std::filesystem::exists(out_png), "Output PNG must exist on disk");

    std::cout << "[PASS] Runtime Slang Wrangle + Vulkan GPU compute & headless PNG (" << out_png
              << ", gpu_ms=" << gpu_ms << ")\n";
}

void test_mcp_operations() {
    sx::mcp::Session session;
    session.init_gpu();

    cymcp::Registry ops(cymcp::Policy::allow_all());
    session.register_mcp_operations(ops);

    const auto desc = ops.describe();
    require(!desc.empty(), "MCP describe() must return registered tools");

    const auto n1 = ops.invoke("graph.add_node", {{"type", "terrain.generate_gpu"}, {"name", "AiTerrain"}});
    const auto n2 = ops.invoke("graph.add_node", {{"type", "scatter.points"}, {"name", "AiTrees"}});
    ops.invoke("graph.connect", {{"from_node", n1.at("id")}, {"to_node", n2.at("id")}});
    const auto cooked = ops.invoke("graph.cook", cymcp::Json::object());
    require(cooked.at("ok").get<bool>(), "MCP graph.cook must succeed");
    require(cooked.at("points").at("count").get<std::size_t>() > 0, "MCP scatter must produce points");

    std::cout << "[PASS] CyMCPSDK operations end-to-end (device="
              << ops.invoke("gpu.info", cymcp::Json::object()).at("device_name").get<std::string>() << ")\n";
}

} // namespace

int main() {
    try {
        test_dag_caching_and_serialization();
        test_slang_runtime_wrangle_and_preview();
        test_mcp_operations();
        std::cout << "ALL PHASE 0 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
