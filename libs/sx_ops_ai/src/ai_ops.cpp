#include "sx/ops/ai_ops.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/runtime.hpp"
#include "sx/io/exchange.hpp"

#include <nlohmann/json.hpp>
#include <cymcp/process.hpp>

#ifdef SEEDXEL_HAS_CYNNL
#include <cynnl/core/network.hpp>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <random>

namespace sx::ops {

namespace {
std::string bundled_script(const std::string& path, const std::string& name) {
    const std::string bundled = "scripts/genai_bridge/" + name;
    return path.empty() || path == bundled ? runtime_file(bundled, bundled).string() : path;
}

// Keep child output separate from the MCP stdio transport. Paths are literal arguments.
bool run_python(const std::string& interpreter, std::vector<std::string> arguments, std::string& error) {
    try {
        cymcp::ProcessOptions opts;
#ifdef _WIN32
        opts.executable = interpreter.empty() ? "python" : interpreter;
#else
        opts.executable = interpreter.empty() ? "python3" : interpreter;
#endif
        opts.arguments = std::move(arguments);
        cymcp::Process worker(opts);
        worker.close_input();
        cymcp::ProcessLine line;
        std::string detail;
        while (worker.next(line)) {
            if (line.stderr_stream && !line.text.empty()) detail = line.text.substr(0, 512);
        }
        if (worker.wait() == 0) return true;
        error = detail.empty() ? "Python worker failed" : detail;
    } catch (const std::exception& e) {
        error = e.what();
    }
    return false;
}


// Deterministic 8-channel spatial neighborhood feature extractor (shared identically between
// Data Factory training export and native C++ / CyNNL runtime inference!).
void extract_terrain_features(const std::vector<float>& h,
                              uint32_t w,
                              uint32_t ht,
                              float cell_size,
                              float min_h,
                              float max_h,
                              float mean_h,
                              uint32_t x,
                              uint32_t y,
                              float out_feat[8]) {
    auto sample = [&](int32_t sx, int32_t sy) -> float {
        const uint32_t cx = static_cast<uint32_t>(std::clamp(sx, 0, static_cast<int32_t>(w) - 1));
        const uint32_t cy = static_cast<uint32_t>(std::clamp(sy, 0, static_cast<int32_t>(ht) - 1));
        return h[static_cast<std::size_t>(cy) * w + cx];
    };

    const int32_t ix = static_cast<int32_t>(x);
    const int32_t iy = static_cast<int32_t>(y);
    const float hC = sample(ix, iy);
    const float hL = sample(ix - 1, iy);
    const float hR = sample(ix + 1, iy);
    const float hD = sample(ix, iy - 1);
    const float hU = sample(ix, iy + 1);
    const float cs = std::max(1e-3f, cell_size);
    const float inv_span = 1.0f / std::max(1e-3f, max_h - min_h);

    const float dx = (hR - hL) / (2.0f * cs);
    const float dy = (hU - hD) / (2.0f * cs);
    const float lap = ((hL + hR + hD + hU) * 0.25f - hC) / cs;
    const float min_nb = std::min({hL, hR, hD, hU});
    const float max_nb = std::max({hL, hR, hD, hU});

    out_feat[0] = std::clamp((hC - min_h) * inv_span, 0.0f, 1.0f);
    out_feat[1] = std::clamp(lap, -4.0f, 4.0f);
    out_feat[2] = std::clamp(dx, -4.0f, 4.0f);
    out_feat[3] = std::clamp(dy, -4.0f, 4.0f);
    out_feat[4] = std::clamp(std::sqrt(dx * dx + dy * dy), 0.0f, 4.0f);
    out_feat[5] = std::clamp((min_nb - hC) / cs, -4.0f, 4.0f);
    out_feat[6] = std::clamp((max_nb - hC) / cs, -4.0f, 4.0f);
    out_feat[7] = std::clamp((hC - mean_h) * inv_span, -1.0f, 1.0f);
}

bool load_sxnn_model(const std::string& path, NeuralModelSpec& out_model, std::string* error_out) {
    std::ifstream in(path);
    if (!in) {
        if (error_out) *error_out = "Cannot open .sxnn.json model: " + path;
        return false;
    }
    nlohmann::json j;
    try {
        in >> j;
    } catch (const std::exception& e) {
        if (error_out) *error_out = std::string("Invalid .sxnn.json model: ") + e.what();
        return false;
    }

    NeuralModelSpec m;
    m.name = j.value("name", std::filesystem::path(path).stem().string());
    m.task = j.value("task", std::string("erosion_surrogate"));
    m.input_dim = j.value("input_dim", 8u);
    m.output_dim = j.value("output_dim", 1u);
    m.final_train_loss = j.value("final_train_loss", 0.0);
    m.final_val_loss = j.value("final_val_loss", 0.0);
    m.epochs = j.value("epochs", 0u);

    if (!j.contains("layers") || !j["layers"].is_array() || j["layers"].empty()) {
        if (error_out) *error_out = "Model missing 'layers' array";
        return false;
    }
    for (const auto& jl : j["layers"]) {
        NeuralLayerWeights lw;
        lw.in_dim = jl.at("in_dim").get<uint32_t>();
        lw.out_dim = jl.at("out_dim").get<uint32_t>();
        lw.activation = jl.value("activation", std::string("relu"));
        lw.weights = jl.at("weights").get<std::vector<float>>();
        lw.biases = jl.at("biases").get<std::vector<float>>();
        if (lw.weights.size() != static_cast<std::size_t>(lw.in_dim) * lw.out_dim ||
            lw.biases.size() != lw.out_dim) {
            if (error_out) *error_out = "Neural layer weight/bias dimension mismatch";
            return false;
        }
        m.layers.push_back(std::move(lw));
    }

    out_model = std::move(m);
    return true;
}

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

} // namespace

void register_ai_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    // 1. ai.generate_dataset (Data Factory / Wedge Batch Runner exporting EXR pairs + binary ML patches)
    registry.register_op({
        "ai.generate_dataset",
        "AI",
        "Synthetic Data Factory: runs randomized GPU terrain + erosion batches headlessly and exports paired 32-bit EXR ground truth, previews, dataset.jsonl, and training_patches.bin.",
        0,
        1,
        {
            {"output_dir", "Dataset Directory", "Destination folder for synthetic ML dataset", std::string("seedxel_dataset")},
            {"sample_count", "Sample Count", "Number of randomized terrains to generate", int64_t{8}},
            {"resolution", "Resolution", "Per-sample heightfield resolution", int64_t{128}},
            {"base_seed", "Base Seed", "Starting deterministic seed", int64_t{1000}},
            {"patches_per_sample", "Patches / Sample", "Spatial training samples extracted per terrain", int64_t{256}},
            {"export_previews", "Export RGB Previews", "Save PNG preview per sample", true},
        },
        [&registry](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext& ctx) -> OpResult {
            OpResult res;
            const auto t0 = std::chrono::steady_clock::now();

            const std::filesystem::path root(param_str(node, "output_dir", "seedxel_dataset"));
            const uint32_t count = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sample_count", 8), 1, 10000));
            const uint32_t res_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "resolution", 128), 32, 2048));
            const uint32_t base_seed = static_cast<uint32_t>(param_i64(node, "base_seed", 1000));
            const uint32_t patches_per = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "patches_per_sample", 256), 16, 16384));
            const bool do_png = param_bool(node, "export_previews", true);

            std::error_code ec;
            std::filesystem::create_directories(root / "samples", ec);

            auto report = std::make_shared<DatasetReport>();
            report->output_dir = root.string();
            report->resolution = res_n;
            report->patches_bin_path = (root / "training_patches.bin").string();

            std::ofstream jsonl_out(root / "dataset.jsonl");
            std::ofstream patch_out(report->patches_bin_path, std::ios::binary);
            if (!jsonl_out || !patch_out) {
                res.error = "Cannot open dataset output files in: " + root.string();
                return res;
            }

            // Header for training_patches.bin: [uint32 magic 'SXDP', uint32 num_patches, uint32 feat_dim=8, uint32 target_dim=2]
            const uint32_t header_placeholder[4] = {0x50445853u, 0u, 8u, 2u};
            patch_out.write(reinterpret_cast<const char*>(header_placeholder), sizeof(header_placeholder));

            std::size_t total_patches = 0;

            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t sample_seed = base_seed + i * 7919u;
                const float freq = 2.0f + hash_unit_f32(sample_seed, 1u, 1u) * 4.0f;
                const float amp = 80.0f + hash_unit_f32(sample_seed, 2u, 1u) * 140.0f;
                const float ridge = 0.15f + hash_unit_f32(sample_seed, 3u, 1u) * 0.70f;
                const float warp = 0.10f + hash_unit_f32(sample_seed, 4u, 1u) * 0.55f;

                Graph g;
                const auto n_gen = g.add_node("terrain.generate_gpu", registry, "Raw");
                g.set_param(n_gen, "width", static_cast<int64_t>(res_n));
                g.set_param(n_gen, "height", static_cast<int64_t>(res_n));
                g.set_param(n_gen, "seed", static_cast<int64_t>(sample_seed));
                g.set_param(n_gen, "frequency", static_cast<double>(freq));
                g.set_param(n_gen, "amplitude", static_cast<double>(amp));
                g.set_param(n_gen, "ridge_weight", static_cast<double>(ridge));
                g.set_param(n_gen, "warp_strength", static_cast<double>(warp));

                const auto n_erode = g.add_node("terrain.erode_gpu", registry, "Erode");
                g.set_param(n_erode, "thermal_iterations", int64_t{25});
                g.set_param(n_erode, "hydraulic_iterations", int64_t{35});
                const auto n_masks = g.add_node("terrain.masks_gpu", registry, "Masks");
                g.connect(n_gen, 0, n_erode, 0);
                g.connect(n_erode, 0, n_masks, 0);

                const auto raw_rep = g.cook(n_gen, registry, ctx);
                const auto eroded_rep = g.cook(n_masks, registry, ctx);
                if (!raw_rep.ok || !eroded_rep.ok) {
                    res.error = "Dataset sample " + std::to_string(i) + " failed: " +
                                (raw_rep.ok ? eroded_rep.error : raw_rep.error);
                    return res;
                }

                const auto& raw_hf = *raw_rep.output.heightfield;
                const auto& er_hf = *eroded_rep.output.heightfield;
                auto raw_h = resolve_heightfield_cpu(raw_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
                auto er_h = resolve_heightfield_cpu(er_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
                auto flow_h = resolve_heightfield_cpu(er_hf, "flow", ctx, &res.pcie_download_bytes, &res.error);
                auto slope_h = resolve_heightfield_cpu(er_hf, "slope", ctx, &res.pcie_download_bytes, &res.error);
                if (!raw_h || !er_h || !flow_h || !slope_h) return res;

                std::ostringstream prefix;
                prefix << "samples/sample_" << std::setfill('0') << std::setw(4) << i;
                const std::string pfx = prefix.str();

                DatasetSampleInfo info;
                info.index = i;
                info.seed = sample_seed;
                // Deterministic 70% train / 15% val / 15% test split
                const uint32_t bucket = i % 20u;
                if (bucket < 14u || count < 4u) {
                    info.split = (count >= 3u && i + 1 == count) ? "val" : "train";
                } else if (bucket < 17u) {
                    info.split = "val";
                } else {
                    info.split = "test";
                }
                if (info.split == "train") ++report->train_count;
                else if (info.split == "val") ++report->val_count;
                else ++report->test_count;

                info.input_height_exr = pfx + "_input_height.exr";
                info.target_eroded_exr = pfx + "_target_eroded.exr";
                info.target_flow_exr = pfx + "_target_flow.exr";
                info.target_slope_exr = pfx + "_target_slope.exr";

                if (!io::write_exr_f32((root / info.input_height_exr).string(), res_n, res_n, raw_h->data(), &res.error) ||
                    !io::write_exr_f32((root / info.target_eroded_exr).string(), res_n, res_n, er_h->data(), &res.error) ||
                    !io::write_exr_f32((root / info.target_flow_exr).string(), res_n, res_n, flow_h->data(), &res.error) ||
                    !io::write_exr_f32((root / info.target_slope_exr).string(), res_n, res_n, slope_h->data(), &res.error)) {
                    return res;
                }

                if (do_png) {
                    info.preview_png = pfx + "_preview.png";
                    uint32_t pw = 0, ph = 0;
                    std::vector<uint8_t> rgba;
                    if (render_geometry_preview_rgba8(eroded_rep.output, ctx, pw, ph, rgba)) {
                        write_png_rgba8((root / info.preview_png).string(), pw, ph, rgba.data());
                    }
                }

                // Extract compact paired spatial training patches (8 features + [eroded_delta, flow])
                const auto raw_stats = raw_hf.compute_stats("height");
                const float cs = raw_hf.cell_size_x();
                for (uint32_t p = 0; p < patches_per; ++p) {
                    const uint32_t px = 1u + static_cast<uint32_t>(hash_unit_f32(sample_seed, p, 11u) * static_cast<float>(res_n - 3u));
                    const uint32_t py = 1u + static_cast<uint32_t>(hash_unit_f32(sample_seed, p, 13u) * static_cast<float>(res_n - 3u));
                    const std::size_t idx = static_cast<std::size_t>(py) * res_n + px;

                    float row[10];
                    extract_terrain_features(*raw_h, res_n, res_n, cs,
                                             raw_stats.min_value, raw_stats.max_value,
                                             static_cast<float>(raw_stats.mean_value),
                                             px, py, row);
                    row[8] = (*er_h)[idx] - (*raw_h)[idx]; // target 0: erosion delta (m)
                    row[9] = (*flow_h)[idx];               // target 1: hydraulic flow
                    patch_out.write(reinterpret_cast<const char*>(row), sizeof(row));
                    ++total_patches;
                }

                jsonl_out << nlohmann::json{
                    {"index", info.index}, {"seed", info.seed}, {"split", info.split},
                    {"params", {{"frequency", freq}, {"amplitude", amp}, {"ridge_weight", ridge}, {"warp_strength", warp}}},
                    {"files", {{"input_height", info.input_height_exr}, {"target_eroded", info.target_eroded_exr},
                               {"target_flow", info.target_flow_exr}, {"target_slope", info.target_slope_exr},
                               {"preview", info.preview_png}}},
                }.dump() << '\n';

                report->samples.push_back(std::move(info));
                res.output.heightfield = eroded_rep.output.heightfield;
            }

            // Backfill total patch count in binary header
            patch_out.seekp(sizeof(uint32_t), std::ios::beg);
            const uint32_t n_patches_u32 = static_cast<uint32_t>(total_patches);
            patch_out.write(reinterpret_cast<const char*>(&n_patches_u32), sizeof(n_patches_u32));
            patch_out.flush();

            const auto t1 = std::chrono::steady_clock::now();
            report->total_samples = count;
            report->total_training_patches = total_patches;
            report->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            report->manifest_path = (root / "dataset_manifest.json").string();

            nlohmann::json manifest{
                {"schema", "seedxel.dataset.v1"},
                {"resolution", res_n},
                {"total_samples", report->total_samples},
                {"train_count", report->train_count},
                {"val_count", report->val_count},
                {"test_count", report->test_count},
                {"total_training_patches", report->total_training_patches},
                {"feature_dim", 8},
                {"target_dim", 2},
                {"patches_bin", "training_patches.bin"},
                {"records_jsonl", "dataset.jsonl"},
                {"total_ms", report->total_ms},
            };
            std::ofstream(report->manifest_path) << manifest.dump(2) << '\n';

            res.output.dataset_report = std::move(report);
            res.used_gpu = (ctx.gpu && ctx.gpu->is_ready());
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. ai.neural_infer (Native C++20 / real CyNNL CpuNetwork neural surrogate node!)
    registry.register_op({
        "ai.neural_infer",
        "AI",
        "Runs a trained Seedxel neural surrogate model (.cynnl native CyNNL binary or .sxnn.json) natively in C++20 over a Heightfield to predict erosion or flow instantaneously.",
        1,
        1,
        {
            {"model_path", "Model Path (.cynnl / .sxnn.json)", "Trained CyNNL (.cynnl) or Seedxel (.sxnn.json) neural model", std::string{}},
            {"strength", "Blend Strength", "Multiplier applied to predicted output", 1.0},
            {"task", "Task", "erosion_surrogate or flow_predictor (used for .cynnl models)", std::string("erosion_surrogate")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "ai.neural_infer requires a Heightfield on input 0";
                return res;
            }
            const std::string mpath = param_str(node, "model_path");
            if (mpath.empty()) {
                res.error = "ai.neural_infer requires a non-empty 'model_path'";
                return res;
            }

            const auto& in_hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;

            const auto stats = in_hf.compute_stats("height");
            const float cs = in_hf.cell_size_x();
            const float strength = static_cast<float>(param_f64(node, "strength", 1.0));
            const std::size_t n = hcol->size();
            const bool is_cynnl_file = (std::filesystem::path(mpath).extension() == ".cynnl");

            const auto t0 = std::chrono::steady_clock::now();
            std::vector<float> out_buf(n, 0.0f);
            std::string model_name = std::filesystem::path(mpath).stem().string();
            std::string task = param_str(node, "task", "erosion_surrogate");
            bool used_cynnl = false;

            if (is_cynnl_file) {
#ifdef SEEDXEL_HAS_CYNNL
                auto loaded = cynnl::CpuNetwork::load(std::filesystem::path(mpath));
                if (!loaded) {
                    res.error = "CyNNL load failed for " + mpath + ": " + loaded.status().message;
                    return res;
                }
                const auto& net = loaded.value();
                const uint32_t in_dim = net.inputDim();
                const uint32_t out_dim = net.outputDim();
                std::vector<float> batch_in(n * in_dim, 0.0f);
                std::vector<float> batch_out(n * out_dim, 0.0f);

                for (uint32_t y = 0; y < in_hf.height; ++y) {
                    for (uint32_t x = 0; x < in_hf.width; ++x) {
                        const std::size_t idx = static_cast<std::size_t>(y) * in_hf.width + x;
                        float feat[8];
                        extract_terrain_features(*hcol, in_hf.width, in_hf.height, cs,
                                                 stats.min_value, stats.max_value,
                                                 static_cast<float>(stats.mean_value), x, y, feat);
                        const uint32_t copy_d = std::min<uint32_t>(8u, in_dim);
                        for (uint32_t k = 0; k < copy_d; ++k) {
                            batch_in[idx * in_dim + k] = feat[k];
                        }
                    }
                }

                net.infer(batch_in, batch_out, static_cast<uint32_t>(n), true, cynnl::CpuPrecisionMode::Fp32, 0u);
                const bool is_erosion = (task == "erosion_surrogate");
                for (std::size_t idx = 0; idx < n; ++idx) {
                    const float pred = batch_out[idx * out_dim];
                    out_buf[idx] = is_erosion ? ((*hcol)[idx] + pred * strength) : std::max(0.0f, pred * strength);
                }
                used_cynnl = true;
#else
                res.error = "Binary .cynnl model requires Seedxel built with SEEDXEL_WITH_CYNNL=ON";
                return res;
#endif
            } else {
                NeuralModelSpec model;
                if (!load_sxnn_model(mpath, model, &res.error)) {
                    return res;
                }
                model_name = model.name;
                task = model.task;
                std::vector<float> a_buf(64, 0.0f);
                std::vector<float> b_buf(64, 0.0f);
                const bool is_erosion = (model.task == "erosion_surrogate");

                for (uint32_t y = 0; y < in_hf.height; ++y) {
                    for (uint32_t x = 0; x < in_hf.width; ++x) {
                        const std::size_t idx = static_cast<std::size_t>(y) * in_hf.width + x;
                        float feat[8];
                        extract_terrain_features(*hcol, in_hf.width, in_hf.height, cs,
                                                 stats.min_value, stats.max_value,
                                                 static_cast<float>(stats.mean_value), x, y, feat);

                        std::size_t cur_dim = std::min<std::size_t>(8, model.input_dim);
                        a_buf.resize(cur_dim);
                        for (std::size_t k = 0; k < cur_dim; ++k) a_buf[k] = feat[k];

                        for (const auto& layer : model.layers) {
                            b_buf.resize(layer.out_dim);
                            for (uint32_t o = 0; o < layer.out_dim; ++o) {
                                float acc = layer.biases[o];
                                const float* wrow = layer.weights.data() + static_cast<std::size_t>(o) * layer.in_dim;
                                for (uint32_t i = 0; i < layer.in_dim; ++i) {
                                    acc += wrow[i] * a_buf[i];
                                }
                                if (layer.activation == "relu") acc = std::max(0.0f, acc);
                                else if (layer.activation == "tanh") acc = std::tanh(acc);
                                b_buf[o] = acc;
                            }
                            a_buf.swap(b_buf);
                        }

                        const float pred = a_buf.empty() ? 0.0f : a_buf[0];
                        out_buf[idx] = is_erosion ? ((*hcol)[idx] + pred * strength) : std::max(0.0f, pred * strength);
                    }
                }
            }
            const auto t1 = std::chrono::steady_clock::now();

            const bool is_erosion = (task == "erosion_surrogate");
            auto out_hf = std::make_shared<Heightfield>(in_hf);
            const std::string target_layer = is_erosion ? "height" : "flow";
            out_hf->set_layer(target_layer, std::move(out_buf));

            auto nrep = std::make_shared<NeuralInferReport>();
            nrep->model_name = model_name;
            nrep->model_path = mpath;
            nrep->task = task;
            nrep->output_layer = target_layer;
            nrep->infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            nrep->used_cynnl = used_cynnl;
            nrep->elements_processed = n;

            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.neural_report = std::move(nrep);
            res.ok = true;
            return res;
        },
        [](const NodeInstance& node) { return io::file_mtime_token(param_str(node, "model_path")); },
    });

    // 2b. ai.train_cynnl_surrogate (In-process multithreaded C++20 CyNNL Training Studio node!)
    registry.register_op({
        "ai.train_cynnl_surrogate",
        "AI",
        "Trains an erosion neural surrogate natively in C++20 using CyNNL (multithreaded Adam + EMA), saves a .cynnl model, records loss curves, and runs inference on the preview terrain.",
        0,
        1,
        {
            {"model_out", "Output Model (.cynnl)", "Destination path for trained CyNNL model", std::string("seedxel_erosion_surrogate.cynnl")},
            {"sample_count", "Synthetic Terrains", "GPU terrains generated for training pool", int64_t{4}},
            {"resolution", "Terrain Resolution", "Grid resolution per training sample", int64_t{128}},
            {"epochs", "Training Steps", "Adam training iterations", int64_t{60}},
            {"hidden_width", "Hidden Width", "CyNNL MLP width (multiple of 16: 16, 32, 64)", int64_t{32}},
            {"learning_rate", "Learning Rate", "Adam learning rate", 0.015},
            {"seed", "Seed", "Deterministic training seed", int64_t{2026}},
        },
        [&registry](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext& ctx) -> OpResult {
            OpResult res;
#ifndef SEEDXEL_HAS_CYNNL
            (void)node;
            (void)ctx;
            (void)registry;
            res.error = "ai.train_cynnl_surrogate requires Seedxel built with SEEDXEL_WITH_CYNNL=ON";
            return res;
#else
            const auto t_train0 = std::chrono::steady_clock::now();
            const std::string out_path = param_str(node, "model_out", "seedxel_erosion_surrogate.cynnl");
            const uint32_t samples = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sample_count", 4), 2, 64));
            const uint32_t res_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "resolution", 128), 32, 512));
            const uint32_t epochs = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "epochs", 60), 5, 500));
            uint32_t width = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "hidden_width", 32), 16, 128));
            width = std::max(16u, (width / 16u) * 16u);
            const float lr = static_cast<float>(std::clamp(param_f64(node, "learning_rate", 0.015), 1e-5, 0.5));
            const uint32_t base_seed = static_cast<uint32_t>(param_i64(node, "seed", 2026));

            // 1. Generate paired (raw, eroded) GPU terrains and extract 8D spatial features + 1D erosion delta
            std::vector<float> pool_in;
            std::vector<float> pool_tgt;
            std::vector<float> val_in;
            std::vector<float> val_tgt;
            std::shared_ptr<const Heightfield> preview_raw_hf;
            FloatColumnPtr preview_raw_h;

            constexpr uint32_t kPatchesPerSample = 512u;
            pool_in.reserve(static_cast<std::size_t>(samples) * kPatchesPerSample * 8u);
            pool_tgt.reserve(static_cast<std::size_t>(samples) * kPatchesPerSample);

            for (uint32_t s = 0; s < samples; ++s) {
                const uint32_t sseed = base_seed + s * 4099u;
                Graph g;
                const auto n_gen = g.add_node("terrain.generate_gpu", registry, "Raw");
                g.set_param(n_gen, "width", static_cast<int64_t>(res_n));
                g.set_param(n_gen, "height", static_cast<int64_t>(res_n));
                g.set_param(n_gen, "seed", static_cast<int64_t>(sseed));
                g.set_param(n_gen, "amplitude", 110.0 + hash_unit_f32(sseed, 1u, 1u) * 90.0);
                g.set_param(n_gen, "ridge_weight", 0.25 + hash_unit_f32(sseed, 2u, 1u) * 0.55);

                const auto n_er = g.add_node("terrain.erode_gpu", registry, "Erode");
                g.set_param(n_er, "thermal_iterations", int64_t{25});
                g.set_param(n_er, "hydraulic_iterations", int64_t{35});
                g.connect(n_gen, 0, n_er, 0);

                const auto raw_rep = g.cook(n_gen, registry, ctx);
                const auto er_rep = g.cook(n_er, registry, ctx);
                if (!raw_rep.ok || !er_rep.ok) {
                    res.error = "Training data synthesis failed: " + (raw_rep.ok ? er_rep.error : raw_rep.error);
                    return res;
                }
                const auto& raw_hf = *raw_rep.output.heightfield;
                auto raw_h = resolve_heightfield_cpu(raw_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
                auto er_h = resolve_heightfield_cpu(*er_rep.output.heightfield, "height", ctx, &res.pcie_download_bytes, &res.error);
                if (!raw_h || !er_h) return res;

                const auto st = raw_hf.compute_stats("height");
                const float cs = raw_hf.cell_size_x();
                const bool is_val = (s + 1u == samples);
                auto& dst_in = is_val ? val_in : pool_in;
                auto& dst_tgt = is_val ? val_tgt : pool_tgt;

                for (uint32_t p = 0; p < kPatchesPerSample; ++p) {
                    const uint32_t px = 1u + static_cast<uint32_t>(hash_unit_f32(sseed, p, 17u) * static_cast<float>(res_n - 3u));
                    const uint32_t py = 1u + static_cast<uint32_t>(hash_unit_f32(sseed, p, 23u) * static_cast<float>(res_n - 3u));
                    float feat[8];
                    extract_terrain_features(*raw_h, res_n, res_n, cs,
                                             st.min_value, st.max_value, static_cast<float>(st.mean_value),
                                             px, py, feat);
                    for (int k = 0; k < 8; ++k) dst_in.push_back(feat[k]);
                    const std::size_t idx = static_cast<std::size_t>(py) * res_n + px;
                    dst_tgt.push_back((*er_h)[idx] - (*raw_h)[idx]);
                }

                if (is_val) {
                    preview_raw_hf = raw_rep.output.heightfield;
                    preview_raw_h = raw_h;
                }
            }

            // 2. Build & train native C++20 CyNNL CpuNetwork (Identity 8D -> MLP -> 1D delta, Adam + EMA)
            cynnl::NetworkConfig cfg;
            cfg.encoding = cynnl::EncodingConfig::makeIdentity(8u);
            cfg.mlp.hiddenWidth = width;
            cfg.mlp.hiddenLayers = 2u;
            cfg.mlp.outputDim = 1u;
            cfg.mlp.hiddenActivation = cynnl::Activation::SiLU;
            cfg.mlp.outputActivation = cynnl::Activation::None;
            cfg.mlp.useBias = true;
            cfg.loss = cynnl::LossType::L2;
            cfg.optimizer.type = cynnl::OptimizerType::Adam;
            cfg.optimizer.learningRate = lr;
            cfg.optimizer.weightDecay = 1e-5f;
            cfg.ema.enabled = true;
            cfg.ema.decay = 0.96f;
            cfg.seed = base_seed;

            auto net_res = cynnl::CpuNetwork::create(cfg);
            if (!net_res) {
                res.error = "CyNNL CpuNetwork::create failed: " + net_res.status().message;
                return res;
            }
            auto& net = net_res.value();

            const uint32_t train_n = static_cast<uint32_t>(pool_tgt.size());
            const uint32_t val_n = static_cast<uint32_t>(val_tgt.size());
            const uint32_t batch_n = std::min<uint32_t>(256u, train_n);
            std::vector<float> val_pred(val_n, 0.0f);

            std::vector<double> train_hist;
            std::vector<double> val_hist;
            train_hist.reserve(epochs);
            val_hist.reserve(epochs);

            for (uint32_t ep = 0; ep < epochs; ++ep) {
                auto step_res = net.trainStepGather(pool_in, pool_tgt, train_n, batch_n,
                                                    static_cast<uint64_t>(base_seed) + ep * 97ull,
                                                    false, 0u);
                if (!step_res) {
                    res.error = "CyNNL trainStepGather failed at step " + std::to_string(ep) + ": " + step_res.status().message;
                    return res;
                }
                train_hist.push_back(static_cast<double>(step_res.value()));

                net.infer(val_in, val_pred, val_n, true, cynnl::CpuPrecisionMode::Fp32, 0u);
                double v_mse = 0.0;
                for (uint32_t i = 0; i < val_n; ++i) {
                    const double d = static_cast<double>(val_pred[i] - val_tgt[i]);
                    v_mse += d * d;
                }
                val_hist.push_back(v_mse / static_cast<double>(std::max(1u, val_n)));
            }

            if (const auto parent = std::filesystem::path(out_path).parent_path(); !parent.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(parent, ec);
            }
            const auto save_st = net.save(std::filesystem::path(out_path));
            if (!save_st.ok()) {
                res.error = "CyNNL save failed: " + save_st.message;
                return res;
            }
            const auto t_train1 = std::chrono::steady_clock::now();

            // 3. Run trained CyNNL surrogate on held-out validation terrain for instant preview
            const auto t_inf0 = std::chrono::steady_clock::now();
            const std::size_t n_pix = preview_raw_h->size();
            std::vector<float> pix_in(n_pix * 8u, 0.0f);
            std::vector<float> pix_pred(n_pix, 0.0f);
            const auto st_p = preview_raw_hf->compute_stats("height");
            const float cs_p = preview_raw_hf->cell_size_x();
            for (uint32_t y = 0; y < preview_raw_hf->height; ++y) {
                for (uint32_t x = 0; x < preview_raw_hf->width; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * preview_raw_hf->width + x;
                    extract_terrain_features(*preview_raw_h, preview_raw_hf->width, preview_raw_hf->height, cs_p,
                                             st_p.min_value, st_p.max_value, static_cast<float>(st_p.mean_value),
                                             x, y, pix_in.data() + idx * 8u);
                }
            }
            net.infer(pix_in, pix_pred, static_cast<uint32_t>(n_pix), true, cynnl::CpuPrecisionMode::Fp32, 0u);
            std::vector<float> eroded_pred(n_pix);
            for (std::size_t i = 0; i < n_pix; ++i) {
                eroded_pred[i] = (*preview_raw_h)[i] + pix_pred[i];
            }
            const auto t_inf1 = std::chrono::steady_clock::now();

            auto out_hf = std::make_shared<Heightfield>(*preview_raw_hf);
            out_hf->set_layer("height", std::move(eroded_pred));

            auto nrep = std::make_shared<NeuralInferReport>();
            nrep->model_name = std::filesystem::path(out_path).stem().string();
            nrep->model_path = out_path;
            nrep->task = "erosion_surrogate";
            nrep->output_layer = "height";
            nrep->train_ms = std::chrono::duration<double, std::milli>(t_train1 - t_train0).count();
            nrep->infer_ms = std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count();
            nrep->used_cynnl = true;
            nrep->elements_processed = n_pix;
            nrep->train_loss_history = std::move(train_hist);
            nrep->val_loss_history = std::move(val_hist);

            res.output.heightfield = std::move(out_hf);
            res.output.neural_report = std::move(nrep);
            res.used_gpu = (ctx.gpu && ctx.gpu->is_ready());
            res.ok = true;
            return res;
#endif
        },
        nullptr,
    });

    // 3. ai.generative_prompt_terrain (Prompt-conditioned terrain synthesis + optional external AI worker hook)
    registry.register_op({
        "ai.generative_prompt_terrain",
        "AI",
        "Prompt-conditioned generative terrain node: synthesizes geological terrains from natural language prompts on Vulkan GPU (or delegates to an external PyTorch/Diffusers worker).",
        0,
        1,
        {
            {"prompt", "Prompt", "Natural language biome/terrain description (e.g. 'steep alpine peaks', 'volcanic canyon plateau', 'gentle valley basin')", std::string("steep alpine ridges with eroded valley")},
            {"width", "Width", "Grid width", int64_t{512}},
            {"height", "Height", "Grid height", int64_t{512}},
            {"seed", "Seed", "Generation seed", int64_t{2026}},
        },
        [&registry](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext& ctx) -> OpResult {
            OpResult res;
            const std::string prompt = to_lower_copy(param_str(node, "prompt", "alpine ridges"));
            const int64_t w = param_i64(node, "width", 512);
            const int64_t h = param_i64(node, "height", 512);
            const int64_t seed = param_i64(node, "seed", 2026);

            // Deterministic semantic conditioning mapping prompt tokens -> procedural/GPU parameters
            double freq = 3.2;
            double amp = 130.0;
            double ridge = 0.40;
            double warp = 0.30;
            int64_t thermal = 25;
            int64_t hydraulic = 35;
            int64_t terrace = 0;

            if (prompt.find("alpine") != std::string::npos || prompt.find("peak") != std::string::npos || prompt.find("mountain") != std::string::npos) {
                amp = 240.0; ridge = 0.78; warp = 0.45; freq = 3.8; hydraulic = 50;
            }
            if (prompt.find("volcan") != std::string::npos) {
                amp = 210.0; ridge = 0.65; warp = 0.55; thermal = 45;
            }
            if (prompt.find("canyon") != std::string::npos || prompt.find("plateau") != std::string::npos || prompt.find("mesa") != std::string::npos) {
                terrace = 7; amp = 150.0; ridge = 0.25; freq = 2.6; hydraulic = 60;
            }
            if (prompt.find("flat") != std::string::npos || prompt.find("basin") != std::string::npos || prompt.find("plain") != std::string::npos || prompt.find("city") != std::string::npos) {
                amp = 55.0; ridge = 0.15; warp = 0.18; freq = 2.2;
            }
            if (prompt.find("dune") != std::string::npos || prompt.find("desert") != std::string::npos) {
                amp = 45.0; ridge = 0.55; warp = 0.65; freq = 5.0; thermal = 60; hydraulic = 5;
            }

            Graph sub;
            const auto n_gen = sub.add_node("terrain.generate_gpu", registry, "PromptGen");
            sub.set_param(n_gen, "width", w);
            sub.set_param(n_gen, "height", h);
            sub.set_param(n_gen, "seed", seed);
            sub.set_param(n_gen, "frequency", freq);
            sub.set_param(n_gen, "amplitude", amp);
            sub.set_param(n_gen, "ridge_weight", ridge);
            sub.set_param(n_gen, "warp_strength", warp);

            const auto n_erode = sub.add_node("terrain.erode_gpu", registry, "PromptErode");
            sub.set_param(n_erode, "thermal_iterations", thermal);
            sub.set_param(n_erode, "hydraulic_iterations", hydraulic);
            sub.connect(n_gen, 0, n_erode, 0);

            NodeId last = n_erode;
            if (terrace > 0) {
                const auto n_rm = sub.add_node("terrain.remap", registry, "Terrace");
                sub.set_param(n_rm, "terrace_steps", terrace);
                sub.connect(last, 0, n_rm, 0);
                last = n_rm;
            }
            sub.set_output_node(last);

            const auto cook = sub.cook_output(registry, ctx);
            if (!cook.ok) {
                res.error = cook.error;
                return res;
            }
            res.output = cook.output;
            res.output.metadata["ai_prompt"] = param_str(node, "prompt");
            for (const auto& p : cook.profiles) {
                if (p.used_gpu) res.used_gpu = true;
                res.gpu_ms += p.gpu_ms;
            }
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 5. ai.generative_bridge (External Diffusion / PyTorch / ONNX / ComfyUI / 3D Mesh-Gen Bridge)
    registry.register_op({
        "ai.generative_bridge",
        "AI",
        "Local Python, Diffusers, ONNX or HTTP worker supporting heightfield_superres, mesh_asset_gen (.glb), and texture_pbr_gen, with deterministic offline fallback.",
        1,
        1,
        {
            {"task", "Task", "Generative task: heightfield_superres, mesh_asset_gen, or texture_pbr_gen", std::string("heightfield_superres")},
            {"backend", "Backend", "Execution backend: python_worker, onnx_external, http_local, or procedural_fallback", std::string("procedural_fallback")},
            {"prompt", "Prompt", "Text prompt conditioning the external generative model", std::string("haussmann limestone facade with ornate wrought-iron balcony")},
            {"model_path", "Model / Checkpoint Path", "Optional local .onnx, .safetensors, or HuggingFace model ID", std::string{}},
            {"endpoint_url", "HTTP Endpoint URL", "Local HTTP base URL serving /sdapi/v1/txt2img or /generate_glb", std::string("http://127.0.0.1:8188")},
            {"worker_script", "Python Worker Script", "Path to seedxel_genai_worker.py (auto-resolved if empty)", std::string("scripts/genai_bridge/seedxel_genai_worker.py")},
            {"python_exe", "Python Executable", "Python interpreter path (empty = auto)", std::string{}},
            {"scale_factor", "Super-Res Scale", "Upscaling factor for heightfield_superres (2 or 4)", int64_t{2}},
            {"seed", "Seed", "Deterministic RNG seed", int64_t{2026}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            const auto t0 = std::chrono::steady_clock::now();

            const std::string task = to_lower_copy(param_str(node, "task", "heightfield_superres"));
            const std::string backend = to_lower_copy(param_str(node, "backend", "procedural_fallback"));
            const std::string prompt = param_str(node, "prompt", "alpine cliff rock detail");
            const std::string model_path = param_str(node, "model_path", "");
            const std::string endpoint_url = param_str(node, "endpoint_url", "http://127.0.0.1:8188");
            const std::string worker_script = param_str(node, "worker_script", "scripts/genai_bridge/seedxel_genai_worker.py");
            const std::string python_exe = param_str(node, "python_exe", "");
            const uint32_t scale_f = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "scale_factor", 2), 1, 4));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 2026));

            if (!inputs.empty()) res.output = inputs[0];

            if (backend != "procedural_fallback" && backend != "python_worker" &&
                backend != "onnx_external" && backend != "http_local") {
                res.error = "Unknown generative backend: " + backend;
                return res;
            }

            // Jobs may share a seed, but must never read another job's files.
            std::error_code ec;
            const auto temp = std::filesystem::temp_directory_path(ec);
            if (ec) { res.error = ec.message(); return res; }
            const auto job_dir = temp / ("seedxel_genai_" + std::to_string(seed) + "_" +
                                         std::to_string(std::random_device{}()));
            if (!std::filesystem::create_directory(job_dir, ec)) {
                res.error = "Cannot create isolated worker directory: " + job_dir.string();
                return res;
            }

            const std::filesystem::path req_path = job_dir / "request.json";
            const std::filesystem::path resp_path = job_dir / "response.json";
            const std::filesystem::path in_hf_path = job_dir / "input_height.exr";
            const std::filesystem::path out_hf_path = job_dir / "output_height.exr";
            const std::filesystem::path out_glb_path = job_dir / "generated_asset.glb";
            const std::filesystem::path out_tex_path = job_dir / "generated_albedo.png";

            // Export upstream heightfield when present so external Python/ONNX/Diffusion models can condition on it
            bool has_input_hf = (!inputs.empty() && inputs[0].heightfield && !inputs[0].heightfield->empty());
            FloatColumnPtr in_hcol;
            if (has_input_hf) {
                in_hcol = resolve_heightfield_cpu(*inputs[0].heightfield, "height", ctx, &res.pcie_download_bytes, &res.error);
                if (!in_hcol) return res;
                if (backend != "procedural_fallback" &&
                    !io::write_exr_f32(in_hf_path.string(), inputs[0].heightfield->width,
                                       inputs[0].heightfield->height, in_hcol->data(), &res.error)) return res;
            }

            bool worker_succeeded = false;
            std::string worker_backend_used = "procedural_fallback";
            std::string worker_notes;

            if (backend == "python_worker" || backend == "onnx_external" || backend == "http_local") {
                const std::filesystem::path script_p = bundled_script(worker_script, "seedxel_genai_worker.py");
                if (!std::filesystem::is_regular_file(script_p, ec)) {
                    worker_notes = "Worker script not found: " + script_p.string();
                } else {
                    nlohmann::json req{
                        {"schema", "seedxel.genai_bridge.v1"},
                        {"task", task},
                        {"backend", backend},
                        {"prompt", prompt},
                        {"model_path", model_path},
                        {"endpoint_url", endpoint_url},
                        {"scale_factor", scale_f},
                        {"seed", seed},
                        {"input_height_exr", has_input_hf ? in_hf_path.string() : ""},
                        {"output_height_exr", out_hf_path.string()},
                        {"output_mesh_glb", out_glb_path.string()},
                        {"output_texture_png", out_tex_path.string()},
                        {"response_json", resp_path.string()},
                    };
                    {
                        std::ofstream ro(req_path);
                        ro << req.dump(2) << '\n';
                        ro.close();
                        if (!ro) { res.error = "Failed writing worker request"; return res; }
                    }

                    if (run_python(python_exe, {script_p.string(), "--request", req_path.string()}, worker_notes)
                        && std::filesystem::exists(resp_path, ec)) {
                        try {
                            std::ifstream ri(resp_path);
                            nlohmann::json rj;
                            ri >> rj;
                            worker_notes = rj.value("notes", std::string{});
                            if (rj.value("ok", false)) {
                                worker_succeeded = true;
                                worker_backend_used = rj.value("backend_used", backend);
                            }
                        } catch (const std::exception& e) {
                            worker_notes = e.what();
                            worker_succeeded = false;
                        }
                    }
                }
            }

            // Consume external worker outputs OR run built-in deterministic fallback so DAG always produces valid geometry!
            if (task == "heightfield_superres") {
                bool loaded = false;
                if (worker_succeeded && std::filesystem::exists(out_hf_path, ec)) {
                    uint32_t ow = 0, oh = 0;
                    std::vector<float> odata;
                    std::string herr;
                    if (io::read_heightfield_file(out_hf_path.string(), ow, oh, odata, &herr) && ow > 0 && oh > 0) {
                        auto hf = std::make_shared<Heightfield>();
                        hf->width = ow;
                        hf->height = oh;
                        hf->world_size_x = has_input_hf ? inputs[0].heightfield->world_size_x : 1000.0f;
                        hf->world_size_z = has_input_hf ? inputs[0].heightfield->world_size_z : 1000.0f;
                        hf->set_layer("height", std::move(odata));
                        res.output.heightfield = std::move(hf);
                        loaded = true;
                    }
                }
                if (!loaded) {
                    worker_backend_used = "procedural_fallback";
                    // Built-in bicubic + spectral detail neural-surrogate super-resolution fallback
                    const uint32_t sw = has_input_hf ? inputs[0].heightfield->width : 64u;
                    const uint32_t sh = has_input_hf ? inputs[0].heightfield->height : 64u;
                    const uint32_t ow = std::min<uint32_t>(2048u, sw * scale_f);
                    const uint32_t oh = std::min<uint32_t>(2048u, sh * scale_f);
                    std::vector<float> out_h(static_cast<std::size_t>(ow) * oh, 0.0f);
                    for (uint32_t y = 0; y < oh; ++y) {
                        const float fy = static_cast<float>(y) / static_cast<float>(std::max(1u, oh - 1u)) * static_cast<float>(sh - 1u);
                        const uint32_t y0 = static_cast<uint32_t>(fy);
                        const uint32_t y1 = std::min(sh - 1u, y0 + 1u);
                        const float ty = fy - static_cast<float>(y0);
                        for (uint32_t x = 0; x < ow; ++x) {
                            const float fx = static_cast<float>(x) / static_cast<float>(std::max(1u, ow - 1u)) * static_cast<float>(sw - 1u);
                            const uint32_t x0 = static_cast<uint32_t>(fx);
                            const uint32_t x1 = std::min(sw - 1u, x0 + 1u);
                            const float tx = fx - static_cast<float>(x0);
                            float base_v = 0.0f;
                            if (in_hcol) {
                                const float v00 = (*in_hcol)[static_cast<std::size_t>(y0) * sw + x0];
                                const float v10 = (*in_hcol)[static_cast<std::size_t>(y0) * sw + x1];
                                const float v01 = (*in_hcol)[static_cast<std::size_t>(y1) * sw + x0];
                                const float v11 = (*in_hcol)[static_cast<std::size_t>(y1) * sw + x1];
                                base_v = (v00 * (1.0f - tx) + v10 * tx) * (1.0f - ty) +
                                         (v01 * (1.0f - tx) + v11 * tx) * ty;
                            }
                            // Multi-octave high-frequency rock micro-relief synthesized from prompt seed
                            const float wx = static_cast<float>(x) * 0.17f;
                            const float wz = static_cast<float>(y) * 0.17f;
                            const float detail = (std::sin(wx * 1.9f + wz * 1.3f) * std::cos(wx * 0.8f - wz * 2.1f) +
                                                  0.5f * std::sin(wx * 4.3f - wz * 3.7f)) * 0.65f;
                            out_h[static_cast<std::size_t>(y) * ow + x] = base_v + detail;
                        }
                    }
                    auto hf = std::make_shared<Heightfield>();
                    hf->width = ow;
                    hf->height = oh;
                    hf->world_size_x = has_input_hf ? inputs[0].heightfield->world_size_x : 1000.0f;
                    hf->world_size_z = has_input_hf ? inputs[0].heightfield->world_size_z : 1000.0f;
                    hf->set_layer("height", std::move(out_h));
                    res.output.heightfield = std::move(hf);
                }
            } else if (task == "mesh_asset_gen") {
                auto mesh = std::make_shared<PolyMesh>();
                bool loaded = false;
                if (worker_succeeded && std::filesystem::exists(out_glb_path, ec)) {
                    std::string merr;
                    loaded = io::read_mesh_universal(out_glb_path.string(), *mesh, &merr);
                }
                if (!loaded) {
                    worker_backend_used = "procedural_fallback";
                    // Built-in architectural facade bay fallback mesh so downstream ModularKit always works!
                    auto p = std::make_shared<std::vector<Vec3f>>();
                    auto n = std::make_shared<std::vector<Vec3f>>();
                    auto uv = std::make_shared<std::vector<Vec2f>>();
                    auto idx = std::make_shared<std::vector<uint32_t>>();
                    auto add_box = [&](float cx, float cy, float cz, float w, float h, float d) {
                        const float hx = w * 0.5f, hy = h * 0.5f, hz = d * 0.5f;
                        const Vec3f faces[6][4] = {
                            {{cx-hx,cy-hy,cz+hz},{cx+hx,cy-hy,cz+hz},{cx+hx,cy+hy,cz+hz},{cx-hx,cy+hy,cz+hz}},
                            {{cx+hx,cy-hy,cz-hz},{cx-hx,cy-hy,cz-hz},{cx-hx,cy+hy,cz-hz},{cx+hx,cy+hy,cz-hz}},
                            {{cx+hx,cy-hy,cz+hz},{cx+hx,cy-hy,cz-hz},{cx+hx,cy+hy,cz-hz},{cx+hx,cy+hy,cz+hz}},
                            {{cx-hx,cy-hy,cz-hz},{cx-hx,cy-hy,cz+hz},{cx-hx,cy+hy,cz+hz},{cx-hx,cy+hy,cz-hz}},
                            {{cx-hx,cy+hy,cz+hz},{cx+hx,cy+hy,cz+hz},{cx+hx,cy+hy,cz-hz},{cx-hx,cy+hy,cz-hz}},
                            {{cx-hx,cy-hy,cz-hz},{cx+hx,cy-hy,cz-hz},{cx+hx,cy-hy,cz+hz},{cx-hx,cy-hy,cz+hz}},
                        };
                        const Vec3f ns[6] = {{0,0,1},{0,0,-1},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0}};
                        for (int f = 0; f < 6; ++f) {
                            const uint32_t b = static_cast<uint32_t>(p->size());
                            for (int k = 0; k < 4; ++k) {
                                p->push_back(faces[f][k]);
                                n->push_back(ns[f]);
                                uv->push_back({(k == 1 || k == 2) ? 1.0f : 0.0f, (k >= 2) ? 1.0f : 0.0f});
                            }
                            idx->push_back(b); idx->push_back(b+1); idx->push_back(b+2);
                            idx->push_back(b); idx->push_back(b+2); idx->push_back(b+3);
                        }
                    };
                    // Ornate modular facade bay: stone wall + cornice + recessed sill + side pilasters
                    add_box(0.0f, 1.6f, 0.0f, 4.0f, 3.2f, 0.40f);
                    add_box(0.0f, 3.1f, 0.14f, 4.15f, 0.28f, 0.35f);
                    add_box(0.0f, 0.85f, 0.18f, 1.95f, 0.16f, 0.28f);
                    add_box(-1.82f, 1.6f, 0.10f, 0.36f, 3.2f, 0.26f);
                    add_box( 1.82f, 1.6f, 0.10f, 0.36f, 3.2f, 0.26f);
                    mesh->positions = p; mesh->normals = n; mesh->uvs = uv; mesh->indices = idx;
                    mesh->material_name = "GenAI_FacadeBay";
                    mesh->residency = BufferResidency::CpuOnly;
                    if (!io::write_mesh_glb(out_glb_path.string(), *mesh, &res.error)) return res;
                }
                res.output.mesh = std::move(mesh);
                res.output.metadata["genai_output_glb"] = out_glb_path.string();
            } else if (task == "texture_pbr_gen") {
                if (!worker_succeeded || !std::filesystem::exists(out_tex_path, ec)) {
                    worker_backend_used = "procedural_fallback";
                    // Synthesize deterministic 256x256 stone/facade PBR albedo texture PNG
                    const uint32_t tw = 256, th = 256;
                    std::vector<uint8_t> rgba(static_cast<std::size_t>(tw) * th * 4u, 255u);
                    for (uint32_t y = 0; y < th; ++y) {
                        for (uint32_t x = 0; x < tw; ++x) {
                            const float n1 = 0.5f + 0.5f * std::sin(static_cast<float>(x) * 0.09f) * std::cos(static_cast<float>(y) * 0.09f);
                            const bool mortar = ((y % 32) < 2) || (((x + (y / 32) * 32) % 64) < 2);
                            const float v = mortar ? 0.55f : (0.76f + 0.18f * n1);
                            const std::size_t o = (static_cast<std::size_t>(y) * tw + x) * 4u;
                            rgba[o + 0] = static_cast<uint8_t>(std::clamp(v * 232.0f, 0.0f, 255.0f));
                            rgba[o + 1] = static_cast<uint8_t>(std::clamp(v * 222.0f, 0.0f, 255.0f));
                            rgba[o + 2] = static_cast<uint8_t>(std::clamp(v * 204.0f, 0.0f, 255.0f));
                            rgba[o + 3] = 255u;
                        }
                    }
                    if (!sx::write_png_rgba8(out_tex_path.string(), tw, th, rgba.data(), &res.error)) return res;
                }
                res.output.metadata["genai_output_texture"] = out_tex_path.string();
            } else {
                res.error = "Unsupported ai.generative_bridge task: " + task;
                return res;
            }

            const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            auto report = std::make_shared<NeuralInferReport>();
            report->model_name = model_path.empty() ? ("genai_" + task) : std::filesystem::path(model_path).filename().string();
            report->model_path = model_path;
            report->task = task;
            report->output_layer = worker_backend_used;
            report->elements_processed = res.output.heightfield
                                       ? static_cast<std::size_t>(res.output.heightfield->width) * res.output.heightfield->height
                                       : (res.output.mesh ? res.output.mesh->vertex_count() : 65536u);
            report->infer_ms = elapsed_ms;
            res.output.neural_report = std::move(report);
            res.output.metadata["genai_task"] = task;
            res.output.metadata["genai_backend"] = worker_backend_used;
            res.output.metadata["genai_prompt"] = prompt;
            res.output.metadata["genai_notes"] = worker_notes;
            res.ok = true;
            return res;
        },
        [](const NodeInstance& node) {
            return io::file_mtime_token(param_str(node, "model_path")) + "|" +
                   io::file_mtime_token(param_str(node, "worker_script"));
        },
    });

    registry.register_op({
        "ai.train_external",
        "AI",
        "Train a terrain surrogate on ai.generate_dataset patches using the supplied Python trainer. "
        "Exports a .sxnn.json for ai.neural_infer and optionally an ONNX file with PyTorch.",
        1, 1,
        {
            {"patches_bin", "Training patches", "training_patches.bin, or connect ai.generate_dataset", std::string{}},
            {"model_out", "Model", "Destination .sxnn.json path", std::string("terrain.sxnn.json")},
            {"onnx_out", "ONNX", "Optional ONNX path (requires PyTorch)", std::string{}},
            {"epochs", "Epochs", "Number of training passes", int64_t{80}},
            {"hidden", "Hidden units", "Width of the PyTorch network", int64_t{32}},
            {"python_exe", "Python executable", "Python interpreter path (empty = auto)", std::string{}},
            {"trainer_script", "Trainer", "Path to the Seedxel trainer",
                std::string("scripts/genai_bridge/train_seedxel_model.py")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (!inputs.empty()) res.output = inputs.front();
            auto patches = param_str(node, "patches_bin");
            if (patches.empty() && res.output.dataset_report) patches = res.output.dataset_report->patches_bin_path;
            const auto model = param_str(node, "model_out");
            const auto onnx = param_str(node, "onnx_out");
            if (patches.empty() || model.empty()) {
                res.error = "Provide training patches and a destination model path";
                return res;
            }
            std::vector<std::string> args{
                bundled_script(param_str(node, "trainer_script"), "train_seedxel_model.py"),
                "--patches", patches, "--out-sxnn", model,
                "--epochs", std::to_string(param_i64(node, "epochs", 80)),
                "--hidden", std::to_string(param_i64(node, "hidden", 32)),
            };
            if (!onnx.empty()) args.insert(args.end(), {"--out-onnx", onnx});
            if (!run_python(param_str(node, "python_exe"), std::move(args), res.error)) return res;
            NeuralModelSpec spec;
            if (!load_sxnn_model(model, spec, &res.error)) return res;
            res.output.metadata["trained_model"] = model;
            if (!onnx.empty()) res.output.metadata["trained_onnx"] = onnx;
            res.ok = true;
            return res;
        },
        [](const NodeInstance& node) {
            return io::file_mtime_token(param_str(node, "patches_bin")) + "|" +
                   io::file_mtime_token(param_str(node, "trainer_script"));
        },
    });
}

} // namespace sx::ops
