#include "sx/mcp/session.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 5 TEST FAILED: " + msg);
    }
}

void test_generative_prompt_terrain() {
    sx::mcp::Session session;
    session.init_gpu();

    const auto n_alp = session.graph().add_node("ai.generative_prompt_terrain", session.registry(), "AlpinePrompt");
    session.graph().set_param(n_alp, "prompt", std::string("steep alpine mountain peaks"));
    session.graph().set_param(n_alp, "width", int64_t{128});
    session.graph().set_param(n_alp, "height", int64_t{128});

    const auto n_flat = session.graph().add_node("ai.generative_prompt_terrain", session.registry(), "FlatPrompt");
    session.graph().set_param(n_flat, "prompt", std::string("flat gentle city valley basin"));
    session.graph().set_param(n_flat, "width", int64_t{128});
    session.graph().set_param(n_flat, "height", int64_t{128});

    const auto r_alp = session.cook(n_alp);
    const auto r_flat = session.cook(n_flat);
    require(r_alp.ok && r_flat.ok, "Prompt-conditioned terrain generation must succeed");

    require(sx::graph::resolve_heightfield_cpu(*r_alp.output.heightfield, "height", session.eval_context()) != nullptr,
            "Alpine heightfield readback failed");
    require(sx::graph::resolve_heightfield_cpu(*r_flat.output.heightfield, "height", session.eval_context()) != nullptr,
            "Flat heightfield readback failed");

    const auto st_alp = r_alp.output.heightfield->compute_stats("height");
    const auto st_flat = r_flat.output.heightfield->compute_stats("height");
    require(st_alp.max_value > st_flat.max_value * 1.5f,
            "Prompt conditioning must differentiate alpine peaks from flat city basin");

    std::cout << "[PASS] Generative Prompt Terrain (alpine max=" << st_alp.max_value
              << " m vs flat basin max=" << st_flat.max_value << " m)\n";
}

void test_closed_loop_data_factory_train_and_neural_infer() {
    sx::mcp::Session session;
    session.init_gpu();

    const auto root = std::filesystem::temp_directory_path() / "seedxel_phase5_closed_loop";
    const auto ds_dir = root / "dataset";
    const auto model_path = root / "erosion_surrogate.sxnn.json";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);

    // 1. Data Factory: generate synthetic paired GPU terrain + erosion dataset!
    const auto n_ds = session.graph().add_node("ai.generate_dataset", session.registry(), "DataFactory");
    session.graph().set_param(n_ds, "output_dir", ds_dir.string());
    session.graph().set_param(n_ds, "sample_count", int64_t{6});
    session.graph().set_param(n_ds, "resolution", int64_t{64});
    session.graph().set_param(n_ds, "patches_per_sample", int64_t{128});
    session.graph().set_param(n_ds, "export_previews", false);
    session.graph().set_output_node(n_ds);

    const auto ds_rep = session.cook();
    require(ds_rep.ok && ds_rep.output.dataset_report, "ai.generate_dataset failed: " + ds_rep.error);
    const auto& dr = *ds_rep.output.dataset_report;
    require(dr.total_samples == 6, "Expected 6 dataset samples");
    require(dr.total_training_patches == 6u * 128u, "Expected 768 spatial training patches");
    require(std::filesystem::exists(dr.manifest_path), "dataset_manifest.json must exist");
    require(std::filesystem::exists(dr.patches_bin_path), "training_patches.bin must exist");

    // 2. Train Neural Erosion Surrogate via Training Studio script!
    const std::filesystem::path trainer = std::filesystem::path(SEEDXEL_SOURCE_DIR) / "python/seedxel_ai/train_surrogate.py";
    require(std::filesystem::exists(trainer), "train_surrogate.py must exist");

#ifdef _WIN32
    const std::string py_fallback = "python";
#else
    const std::string py_fallback = "python3";
#endif
    const std::string py_exe = std::string(SEEDXEL_PYTHON_EXE).empty() ? py_fallback : std::string(SEEDXEL_PYTHON_EXE);
#ifdef _WIN32
    const std::string cmd = "\"\"" + py_exe + "\" \"" + trainer.string() + "\" --dataset \"" + ds_dir.string() +
                            "\" --out \"" + model_path.string() + "\" --task erosion_surrogate --epochs 15\"";
#else
    const std::string cmd = "\"" + py_exe + "\" \"" + trainer.string() + "\" --dataset \"" + ds_dir.string() +
                            "\" --out \"" + model_path.string() + "\" --task erosion_surrogate --epochs 15";
#endif
    const int rc = std::system(cmd.c_str());
    require(rc == 0, "Training Studio script failed with exit code " + std::to_string(rc));
    require(std::filesystem::exists(model_path), "Trained .sxnn.json model must exist");

    nlohmann::json mj;
    std::ifstream(model_path) >> mj;
    const double init_val = mj.at("initial_val_loss").get<double>();
    const double final_val = mj.at("final_val_loss").get<double>();
    require(std::isfinite(final_val) && final_val <= init_val * 1.05,
            "Trained surrogate validation loss did not converge properly");

    // 3. Re-import trained model straight into Seedxel's native C++20 `ai.neural_infer` node!
    const auto n_gen = session.graph().add_node("terrain.generate_gpu", session.registry(), "UnseenTerrain");
    session.graph().set_param(n_gen, "width", int64_t{128});
    session.graph().set_param(n_gen, "height", int64_t{128});
    session.graph().set_param(n_gen, "seed", int64_t{88888});
    const auto n_inf = session.graph().add_node("ai.neural_infer", session.registry(), "NeuralErode");
    session.graph().set_param(n_inf, "model_path", model_path.string());
    session.graph().connect(n_gen, 0, n_inf, 0);

    const auto inf_rep = session.cook(n_inf);
    require(inf_rep.ok && inf_rep.output.neural_report, "ai.neural_infer failed: " + inf_rep.error);
    const auto& nr = *inf_rep.output.neural_report;
    require(nr.elements_processed == 128u * 128u, "Expected 16384 elements inferred");

    const auto pred_col = inf_rep.output.heightfield->layer("height");
    require(pred_col && pred_col->size() == 128u * 128u, "Predicted height layer missing");
    for (float v : *pred_col) {
        require(std::isfinite(v), "NaN/Inf detected in neural surrogate output");
    }

    std::cout << "[PASS] Closed-Loop AI Factory (6 GPU terrains, " << dr.total_training_patches
              << " patches -> Trained Surrogate val MSE " << init_val << " -> " << final_val
              << " -> Native C++ ai.neural_infer 128x128 in " << nr.infer_ms << " ms)\n";
}

} // namespace

int main() {
    try {
        test_generative_prompt_terrain();
        test_closed_loop_data_factory_train_and_neural_infer();
        std::cout << "ALL PHASE 5 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
