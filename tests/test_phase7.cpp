#include "sx/core/hash.hpp"
#include "sx/core/image_io.hpp"
#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 7 TEST FAILED: " + msg);
    }
}

void test_cynnl_native_train_and_infer() {
#ifndef SEEDXEL_HAS_CYNNL
    std::cout << "[SKIP] CyNNL native C++20 train & infer test (built without SEEDXEL_WITH_CYNNL)\n";
    return;
#else
    sx::mcp::Session session;
    session.init_gpu();

    const auto model_path = (std::filesystem::temp_directory_path() / "seedxel_phase7_cynnl.cynnl").string();
    std::error_code ec;
    std::filesystem::remove(model_path, ec);

    const auto n_tr = session.graph().add_node("ai.train_cynnl_surrogate", session.registry(), "CyNNLTrain");
    session.graph().set_param(n_tr, "model_out", model_path);
    session.graph().set_param(n_tr, "sample_count", int64_t{4});
    session.graph().set_param(n_tr, "resolution", int64_t{64});
    session.graph().set_param(n_tr, "epochs", int64_t{50});
    session.graph().set_param(n_tr, "hidden_width", int64_t{32});
    session.graph().set_output_node(n_tr);

    const auto tr_rep = session.cook();
    require(tr_rep.ok, "ai.train_cynnl_surrogate failed: " + tr_rep.error);
    require(tr_rep.output.neural_report && tr_rep.output.neural_report->used_cynnl,
            "CyNNL trainer must report used_cynnl == true");
    require(std::filesystem::exists(model_path), "Trained .cynnl binary file missing");
    const auto& vh = tr_rep.output.neural_report->val_loss_history;
    require(vh.size() == 50u, "Expected 50 validation loss epochs");
    require(vh.back() < vh.front(), "CyNNL validation MSE should decrease during training (" +
                                        std::to_string(vh.front()) + " -> " + std::to_string(vh.back()) + ")");

    // Now load the saved .cynnl binary model on an unseen 128x128 terrain via ai.neural_infer!
    sx::mcp::Session inf_sess;
    inf_sess.init_gpu();
    const auto n_gen = inf_sess.graph().add_node("terrain.generate_gpu", inf_sess.registry(), "UnseenTerrain");
    inf_sess.graph().set_param(n_gen, "width", int64_t{128});
    inf_sess.graph().set_param(n_gen, "height", int64_t{128});
    inf_sess.graph().set_param(n_gen, "seed", int64_t{9991});
    const auto n_inf = inf_sess.graph().add_node("ai.neural_infer", inf_sess.registry(), "CyNNLInfer");
    inf_sess.graph().set_param(n_inf, "model_path", model_path);
    inf_sess.graph().connect(n_gen, 0, n_inf, 0);
    inf_sess.graph().set_output_node(n_inf);

    const auto raw_rep = inf_sess.cook(n_gen);
    const auto inf_rep = inf_sess.cook(n_inf);
    require(raw_rep.ok && inf_rep.ok, "CyNNL .cynnl inference cook failed: " + inf_rep.error);
    require(inf_rep.output.neural_report && inf_rep.output.neural_report->used_cynnl,
            "ai.neural_infer on .cynnl must report used_cynnl == true");

    auto raw_h = sx::graph::resolve_heightfield_cpu(*raw_rep.output.heightfield, "height", inf_sess.eval_context());
    auto inf_h = sx::graph::resolve_heightfield_cpu(*inf_rep.output.heightfield, "height", inf_sess.eval_context());
    require(raw_h && inf_h && raw_h->size() == inf_h->size(), "Missing heightfields");
    double max_delta = 0.0;
    for (std::size_t i = 0; i < raw_h->size(); ++i) {
        max_delta = std::max(max_delta, std::abs(static_cast<double>((*inf_h)[i] - (*raw_h)[i])));
    }
    require(max_delta > 0.01, "CyNNL neural inference must modify terrain heights");

    std::cout << "[PASS] Real Read-Only CyNNL C++20 Train & Infer (val MSE "
              << vh.front() << " -> " << vh.back() << " in " << tr_rep.output.neural_report->train_ms
              << " ms | 128x128 .cynnl infer in " << inf_rep.output.neural_report->infer_ms << " ms)\n";
#endif
}

void test_python_wrangle_operator() {
    sx::mcp::Session session;
    session.init_gpu();

    const auto n_gen = session.graph().add_node("terrain.generate_gpu", session.registry(), "BaseTerrain");
    session.graph().set_param(n_gen, "width", int64_t{64});
    session.graph().set_param(n_gen, "height", int64_t{64});

    const auto n_py = session.graph().add_node("python.wrangle", session.registry(), "PyWrangle");
    session.graph().set_param(
        n_py, "code",
        std::string("for i in range(len(heights)):\n"
                    "    heights[i] = heights[i] * param0 + param1\n"
                    "metadata['py_tag'] = 'phase7_verified'\n"));
    session.graph().set_param(n_py, "param0", 0.5);
    session.graph().set_param(n_py, "param1", 42.0);
    session.graph().connect(n_gen, 0, n_py, 0);
    session.graph().set_output_node(n_py);

    const auto raw_rep = session.cook(n_gen);
    const auto py_rep = session.cook(n_py);
    require(raw_rep.ok && py_rep.ok, "python.wrangle cook failed: " + py_rep.error);
    require(py_rep.output.metadata.contains("py_tag") && py_rep.output.metadata.at("py_tag") == "phase7_verified",
            "python.wrangle metadata not propagated");

    auto raw_h = sx::graph::resolve_heightfield_cpu(*raw_rep.output.heightfield, "height", session.eval_context());
    auto py_h = sx::graph::resolve_heightfield_cpu(*py_rep.output.heightfield, "height", session.eval_context());
    require(raw_h && py_h && raw_h->size() == py_h->size(), "python.wrangle heightfield missing");
    for (std::size_t i = 0; i < raw_h->size(); i += 17) {
        const float expected = (*raw_h)[i] * 0.5f + 42.0f;
        require(std::abs((*py_h)[i] - expected) < 1e-3f, "python.wrangle math mismatch");
    }

    std::cout << "[PASS] Embedded python.wrangle DAG operator (64x64 exact float32 transform + metadata)\n";
}

void test_gpu_indirect_instancing_culling_and_pcf_shadows() {
    sx::mcp::Session session;
    if (!session.init_gpu()) {
        std::cout << "[SKIP] GPU indirect instancing & shadows test (no GPU)\n";
        return;
    }

    // Generate terrain and scatter 100,000 trees/shrubs for GPU compute frustum culling + vkCmdDrawIndexedIndirect!
    const auto n_gen = session.graph().add_node("terrain.generate_gpu", session.registry(), "ForestBasin");
    session.graph().set_param(n_gen, "width", int64_t{256});
    session.graph().set_param(n_gen, "height", int64_t{256});
    session.graph().set_param(n_gen, "amplitude", 110.0);
    session.graph().set_output_node(n_gen);
    const auto rep = session.cook();
    require(rep.ok && rep.output.heightfield, "Base terrain cook failed");

    auto geo = rep.output;
    const auto& hf = *geo.heightfield;
    auto hcol = sx::graph::resolve_heightfield_cpu(hf, "height", session.eval_context());
    require(hcol != nullptr, "Failed to resolve terrain height");

    auto inst = std::make_shared<sx::InstanceSet>();
    inst->prototypes.push_back({0u, "Pine", "canopy_tree", "pine.glb", 2.0f, 0.7f, 1.3f, 0u});
    inst->prototypes.push_back({1u, "Spruce", "canopy_tree", "spruce.glb", 2.0f, 0.7f, 1.3f, 0u});
    constexpr uint32_t kCount = 100000u;
    inst->positions.reserve(kCount);
    inst->normals.reserve(kCount);
    inst->scales.reserve(kCount);
    inst->yaw_radians.reserve(kCount);
    inst->prototype_ids.reserve(kCount);
    inst->health.reserve(kCount);

    for (uint32_t i = 0; i < kCount; ++i) {
        const float u = sx::hash_unit_f32(7070u, i, 1u);
        const float v = sx::hash_unit_f32(7070u, i, 2u);
        const uint32_t gx = static_cast<uint32_t>(u * static_cast<float>(hf.width - 1u));
        const uint32_t gy = static_cast<uint32_t>(v * static_cast<float>(hf.height - 1u));
        const float y = (*hcol)[static_cast<std::size_t>(gy) * hf.width + gx];
        inst->positions.push_back({u * hf.world_size_x, y, v * hf.world_size_z});
        inst->normals.push_back({0.0f, 1.0f, 0.0f});
        inst->scales.push_back(0.65f + sx::hash_unit_f32(7070u, i, 3u) * 0.65f);
        inst->yaw_radians.push_back(sx::hash_unit_f32(7070u, i, 4u) * 6.283185f);
        inst->prototype_ids.push_back(i & 1u);
        inst->health.push_back(1.0f);
    }
    geo.instances = inst;

    // 1. Wide auto-framed shot with 2048x2048 PCF shadows + 100,000 GPU indirect instances
    sx::viewport::Render3DOptions wide_opts;
    wide_opts.width = 800;
    wide_opts.height = 600;
    wide_opts.enable_shadows = true;
    wide_opts.auto_frame = true;
    std::vector<uint8_t> rgba_wide;
    const auto st_wide = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(geo, session.eval_context(), wide_opts, rgba_wide);
    require(st_wide.ok, "Wide 100k indirect render failed: " + st_wide.error);
    require(st_wide.used_indirect_instancing && st_wide.used_shadows, "Must use GPU indirect instancing & PCF shadows");
    require(st_wide.instances_submitted == kCount, "Submitted instance count mismatch");
    require(st_wide.instances_visible > 50000u, "Wide shot should see >50k instances");

    // 2. Close-up zoomed camera to verify GPU compute frustum culling actively culls off-screen instances!
    sx::viewport::Render3DOptions close_opts = wide_opts;
    close_opts.auto_frame = false;
    close_opts.camera = st_wide.used_camera;
    close_opts.camera.distance = 140.0f;
    close_opts.camera.pitch_rad = 0.25f;
    std::vector<uint8_t> rgba_close;
    const auto st_close = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(geo, session.eval_context(), close_opts, rgba_close);
    require(st_close.ok, "Close-up 100k indirect render failed: " + st_close.error);
    require(st_close.instances_visible > 100u && st_close.instances_visible < kCount / 2u,
            "GPU compute frustum culling must cull off-frustum instances (visible=" +
                std::to_string(st_close.instances_visible) + " / " + std::to_string(kCount) + ")");

    const auto out_png = (std::filesystem::temp_directory_path() / "seedxel_phase7_100k_forest.png").string();
    std::string err;
    require(sx::write_png_rgba8(out_png, st_close.width, st_close.height, rgba_close.data(), &err), "PNG save failed: " + err);

    std::cout << "[PASS] GPU Indirect Instancing + Compute Frustum Culling + 2048x2048 PCF Shadows "
              << "(100k submitted -> wide " << st_wide.instances_visible << " vis in " << st_wide.gpu_ms
              << " ms | close-up culled to " << st_close.instances_visible << " vis in " << st_close.gpu_ms << " ms)\n";
}

} // namespace

int main() {
    try {
        test_cynnl_native_train_and_infer();
        test_python_wrangle_operator();
        test_gpu_indirect_instancing_culling_and_pcf_shadows();
        std::cout << "ALL PHASE 7 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
