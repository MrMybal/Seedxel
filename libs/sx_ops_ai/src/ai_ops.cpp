#include "sx/ops/ai_ops.hpp"
#include "python_worker.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/process.hpp"
#include "sx/io/exchange.hpp"

#include <nlohmann/json.hpp>

#ifdef SEEDXEL_HAS_CYNNL
#include <cynnl/core/network.hpp>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <optional>

namespace sx::ops {

namespace {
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

// Channels produced by extract_terrain_features: no model can read more.
constexpr uint32_t kFeatureDim = 8;

enum class NeuronActivation { Linear, Relu, Tanh };

bool parse_activation(const std::string& name, NeuronActivation& out) {
    if (name == "relu") out = NeuronActivation::Relu;
    else if (name == "tanh") out = NeuronActivation::Tanh;
    else if (name == "linear" || name == "none" || name == "identity") out = NeuronActivation::Linear;
    else return false;
    return true;
}

bool is_known_task(const std::string& task) { return task == "erosion_surrogate" || task == "flow_predictor"; }

// Fails unless the layers form a chain that reads kFeatureDim channels at most: inference indexes the weights
// without any further check.
bool validate_model(const NeuralModelSpec& m, std::string& why) {
    if (!is_known_task(m.task)) {
        why = "unknown task '" + m.task + "' (erosion_surrogate, flow_predictor)";
        return false;
    }
    if (m.layers.empty()) { why = "the model has no layer"; return false; }
    if (m.input_dim == 0 || m.input_dim > kFeatureDim) {
        why = "input_dim is " + std::to_string(m.input_dim) + ", but Seedxel provides 1 to " + std::to_string(kFeatureDim) + " features";
        return false;
    }
    uint32_t dim = m.input_dim;
    for (std::size_t i = 0; i < m.layers.size(); ++i) {
        const NeuralLayerWeights& l = m.layers[i];
        const std::string where = "layer " + std::to_string(i) + ": ";
        if (l.in_dim != dim) {
            why = where + "in_dim is " + std::to_string(l.in_dim) + ", but it receives " + std::to_string(dim) + " values";
            return false;
        }
        if (l.out_dim == 0) { why = where + "out_dim is 0"; return false; }
        if (l.weights.size() != static_cast<std::size_t>(l.in_dim) * l.out_dim || l.biases.size() != l.out_dim) {
            why = where + "expected " + std::to_string(static_cast<std::size_t>(l.in_dim) * l.out_dim) + " weights and " +
                  std::to_string(l.out_dim) + " biases, found " + std::to_string(l.weights.size()) + " and " + std::to_string(l.biases.size());
            return false;
        }
        const auto finite = [](float v) { return std::isfinite(v); };
        if (!std::all_of(l.weights.begin(), l.weights.end(), finite) || !std::all_of(l.biases.begin(), l.biases.end(), finite)) {
            why = where + "weights must be finite numbers";
            return false;
        }
        NeuronActivation a;
        if (!parse_activation(l.activation, a)) {
            why = where + "unknown activation '" + l.activation + "' (relu, tanh, linear)";
            return false;
        }
        dim = l.out_dim;
    }
    if (m.output_dim != dim) {
        why = "output_dim is " + std::to_string(m.output_dim) + ", but the last layer gives " + std::to_string(dim) + " values";
        return false;
    }
    return true;
}

bool load_sxnn_model(const std::string& path, NeuralModelSpec& out_model, std::string* error_out) {
    std::ifstream in(path_from_utf8(path));
    if (!in) {
        if (error_out) *error_out = "Cannot open .sxnn.json model: " + path;
        return false;
    }
    NeuralModelSpec m;
    std::string why;
    try {
        nlohmann::json j;
        in >> j;
        m.name = j.value("name", path_to_utf8(path_from_utf8(path).stem()));
        m.task = j.value("task", std::string("erosion_surrogate"));
        m.input_dim = j.value("input_dim", kFeatureDim);
        m.final_train_loss = j.value("final_train_loss", 0.0);
        m.final_val_loss = j.value("final_val_loss", 0.0);
        m.epochs = j.value("epochs", 0u);
        for (const auto& jl : j.at("layers")) {
            NeuralLayerWeights lw;
            lw.in_dim = jl.at("in_dim").get<uint32_t>();
            lw.out_dim = jl.at("out_dim").get<uint32_t>();
            lw.activation = jl.value("activation", std::string("relu"));
            lw.weights = jl.at("weights").get<std::vector<float>>();
            lw.biases = jl.at("biases").get<std::vector<float>>();
            m.layers.push_back(std::move(lw));
        }
        m.output_dim = j.value("output_dim", m.layers.empty() ? 1u : m.layers.back().out_dim);
    } catch (const std::exception& e) {
        why = e.what();
    }
    if (!why.empty() || !validate_model(m, why)) {
        if (error_out) *error_out = "Invalid .sxnn.json model " + path + ": " + why;
        return false;
    }
    out_model = std::move(m);
    return true;
}

// Evaluates a validated model on `count` pixels stored as channels (values[channel * count + pixel]).
// Returns the first output channel in `values`.
void evaluate_mlp(const NeuralModelSpec& model,
                  const std::vector<NeuronActivation>& activations,
                  std::size_t count,
                  std::vector<float>& values,
                  std::vector<float>& scratch) {
    for (std::size_t l = 0; l < model.layers.size(); ++l) {
        const NeuralLayerWeights& layer = model.layers[l];
        // Only the first output of the last layer is read.
        const uint32_t outs = l + 1u == model.layers.size() ? 1u : layer.out_dim;
        scratch.resize(static_cast<std::size_t>(outs) * count);
        for (uint32_t o = 0; o < outs; ++o) {
            float* dst = scratch.data() + static_cast<std::size_t>(o) * count;
            std::fill(dst, dst + count, layer.biases[o]);
            const float* weights = layer.weights.data() + static_cast<std::size_t>(o) * layer.in_dim;
            for (uint32_t i = 0; i < layer.in_dim; ++i) {
                const float w = weights[i];
                const float* src = values.data() + static_cast<std::size_t>(i) * count;
                for (std::size_t p = 0; p < count; ++p) dst[p] += w * src[p];
            }
            if (activations[l] == NeuronActivation::Relu) {
                for (std::size_t p = 0; p < count; ++p) dst[p] = std::max(0.0f, dst[p]);
            } else if (activations[l] == NeuronActivation::Tanh) {
                for (std::size_t p = 0; p < count; ++p) dst[p] = std::tanh(dst[p]);
            }
        }
        values.swap(scratch);
    }
}

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string script_token(const std::string& requested, const std::string& name) {
    std::filesystem::path script;
    std::string error;
    return resolve_script(requested, name, script, error) ? io::file_mtime_token(path_to_utf8(script)) : error;
}

bool read_bytes(const std::filesystem::path& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return !in.bad();
}

// Moves a generated file to <temp>/seedxel_genai/<content hash><extension>, where it outlives the job. The same
// content always has the same name, so cooking again adds no file.
bool keep_generated_file(const std::filesystem::path& file, std::filesystem::path& kept, std::string& error) {
    std::string bytes;
    if (!read_bytes(file, bytes)) { error = "Cannot read generated file: " + path_to_utf8(file); return false; }
    uint64_t hash = 14695981039346656037ull;
    for (const char c : bytes) hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    std::ostringstream name;
    name << std::hex << std::setfill('0') << std::setw(16) << hash;

    std::error_code ec;
    const auto dir = std::filesystem::temp_directory_path(ec) / "seedxel_genai";
    std::filesystem::create_directories(dir, ec);
    kept = dir / (name.str() + path_to_utf8(file.extension()));
    std::string existing;
    if (read_bytes(kept, existing) && existing == bytes) return true;
    std::filesystem::rename(file, kept, ec);
    if (ec) std::filesystem::copy_file(file, kept, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) { error = "Cannot store generated file " + path_to_utf8(kept) + ": " + ec.message(); return false; }
    return true;
}

// Resamples a layer over the same extent, border samples staying on the border.
enum class Resample { Nearest, Bilinear, CatmullRom };

std::vector<float> resample_layer(const std::vector<float>& src, uint32_t sw, uint32_t sh, uint32_t ow, uint32_t oh, Resample mode) {
    std::vector<float> out(static_cast<std::size_t>(ow) * oh);
    const auto position = [](uint32_t i, uint32_t to, uint32_t from) {
        return to > 1u ? static_cast<double>(i) * static_cast<double>(from - 1u) / static_cast<double>(to - 1u) : 0.0;
    };
    const auto cubic = [](float a, float b, float c, float d, float t) {
        return b + 0.5f * t * (c - a + t * (2.0f * a - 5.0f * b + 4.0f * c - d + t * (3.0f * (b - c) + d - a)));
    };
    parallel_for(0, oh, 32, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const double fy = position(static_cast<uint32_t>(y), oh, sh);
            const auto y0 = std::min<int64_t>(static_cast<int64_t>(fy), sh - 1);
            const float ty = static_cast<float>(fy - static_cast<double>(y0));
            for (uint32_t x = 0; x < ow; ++x) {
                const double fx = position(x, ow, sw);
                const auto x0 = std::min<int64_t>(static_cast<int64_t>(fx), sw - 1);
                const float tx = static_cast<float>(fx - static_cast<double>(x0));
                const auto at = [&](int64_t cx, int64_t cy) {
                    return src[static_cast<std::size_t>(std::clamp<int64_t>(cy, 0, sh - 1)) * sw + static_cast<std::size_t>(std::clamp<int64_t>(cx, 0, sw - 1))];
                };
                float v;
                if (mode == Resample::Nearest) {
                    v = at(x0 + (tx >= 0.5f ? 1 : 0), y0 + (ty >= 0.5f ? 1 : 0));
                } else if (mode == Resample::Bilinear) {
                    const float top = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * tx;
                    const float bottom = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * tx;
                    v = top + (bottom - top) * ty;
                } else {
                    float rows[4];
                    for (int k = 0; k < 4; ++k) {
                        rows[k] = cubic(at(x0 - 1, y0 + k - 1), at(x0, y0 + k - 1), at(x0 + 1, y0 + k - 1), at(x0 + 2, y0 + k - 1), tx);
                    }
                    v = cubic(rows[0], rows[1], rows[2], rows[3], ty);
                }
                out[y * ow + x] = v;
            }
        }
    });
    return out;
}

// Smooth random field in [-1, 1] on the integer lattice.
float value_noise(float x, float y, uint32_t seed) {
    const float fx = std::floor(x), fy = std::floor(y);
    const auto ix = static_cast<uint32_t>(static_cast<int32_t>(fx)), iy = static_cast<uint32_t>(static_cast<int32_t>(fy));
    float tx = x - fx, ty = y - fy;
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);
    const float a = hash_unit_f32(seed, ix, iy), b = hash_unit_f32(seed, ix + 1u, iy);
    const float c = hash_unit_f32(seed, ix, iy + 1u), d = hash_unit_f32(seed, ix + 1u, iy + 1u);
    return 2.0f * ((a + (b - a) * tx) * (1.0f - ty) + (c + (d - c) * tx) * ty) - 1.0f;
}

} // namespace

void register_ai_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    // 1. ai.generate_dataset (Data Factory / Wedge Batch Runner exporting EXR pairs + binary ML patches)
    registry.register_op({
        "ai.generate_dataset",
        "AI",
        "Synthetic Data Factory: runs randomized GPU terrain + erosion batches headlessly and exports paired 32-bit EXR ground truth, previews, dataset.jsonl, and one patch file per split: training_patches.bin, val_patches.bin and test_patches.bin never share a terrain.",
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

            const std::filesystem::path root = path_from_utf8(param_str(node, "output_dir", "seedxel_dataset"));
            const uint32_t count = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sample_count", 8), 1, 10000));
            const uint32_t res_n = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "resolution", 128), 32, 2048));
            const uint32_t base_seed = static_cast<uint32_t>(param_i64(node, "base_seed", 1000));
            const uint32_t patches_per = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "patches_per_sample", 256), 16, 16384));
            const bool do_png = param_bool(node, "export_previews", true);

            std::error_code ec;
            std::filesystem::create_directories(root / "samples", ec);

            auto report = std::make_shared<DatasetReport>();
            report->output_dir = path_to_utf8(root);
            report->resolution = res_n;
            report->patches_bin_path = path_to_utf8(root / "training_patches.bin");

            // One patch file per split: [uint32 magic 'SXDP', uint32 num_patches, uint32 feat_dim=8, uint32 target_dim=2] + rows
            static constexpr const char* kSplits[3] = {"train", "val", "test"};
            static constexpr const char* kPatchFiles[3] = {"training_patches.bin", "val_patches.bin", "test_patches.bin"};
            const std::filesystem::path jsonl_path = root / "dataset.jsonl";
            std::ofstream jsonl_out(jsonl_path);
            std::ofstream patch_out[3];
            using PatchRow = std::array<float, 10>;
            std::vector<PatchRow> patch_rows[3];
            uint32_t split_patches[3] = {0u, 0u, 0u};
            for (int s = 0; s < 3; ++s) {
                patch_out[s].open(root / kPatchFiles[s], std::ios::binary);
                const uint32_t header_placeholder[4] = {0x50445853u, 0u, 8u, 2u};
                patch_out[s].write(reinterpret_cast<const char*>(header_placeholder), sizeof(header_placeholder));
                res.written_files.push_back(path_to_utf8(root / kPatchFiles[s]));
            }
            res.written_files.push_back(path_to_utf8(jsonl_path));
            if (!jsonl_out || !patch_out[0] || !patch_out[1] || !patch_out[2]) {
                res.error = "Cannot open dataset output files in: " + path_to_utf8(root);
                return res;
            }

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

                const std::pair<const std::string*, const std::vector<float>*> exrs[] = {
                    {&info.input_height_exr, raw_h.get()}, {&info.target_eroded_exr, er_h.get()},
                    {&info.target_flow_exr, flow_h.get()}, {&info.target_slope_exr, slope_h.get()}};
                for (const auto& [name, data] : exrs) {
                    const std::string file = path_to_utf8(root / *name);
                    if (!io::write_exr_f32(file, res_n, res_n, data->data(), &res.error)) return res;
                    res.written_files.push_back(file);
                }

                if (do_png) {
                    info.preview_png = pfx + "_preview.png";
                    uint32_t pw = 0, ph = 0;
                    std::vector<uint8_t> rgba;
                    if (render_geometry_preview_rgba8(eroded_rep.output, ctx, pw, ph, rgba)) {
                        const std::string file = path_to_utf8(root / info.preview_png);
                        if (!write_png_rgba8(file, pw, ph, rgba.data(), &res.error)) return res;
                        res.written_files.push_back(file);
                    } else {
                        info.preview_png.clear();
                    }
                }

                // Extract compact paired spatial training patches (8 features + [eroded_delta, flow])
                const auto raw_stats = raw_hf.compute_stats("height");
                const float cs = raw_hf.cell_size_x();
                const std::size_t split = info.split == kSplits[0] ? 0u : (info.split == kSplits[1] ? 1u : 2u);
                for (uint32_t p = 0; p < patches_per; ++p) {
                    const uint32_t px = 1u + static_cast<uint32_t>(hash_unit_f32(sample_seed, p, 11u) * static_cast<float>(res_n - 3u));
                    const uint32_t py = 1u + static_cast<uint32_t>(hash_unit_f32(sample_seed, p, 13u) * static_cast<float>(res_n - 3u));
                    const std::size_t idx = static_cast<std::size_t>(py) * res_n + px;

                    PatchRow row;
                    extract_terrain_features(*raw_h, res_n, res_n, cs,
                                             raw_stats.min_value, raw_stats.max_value,
                                             static_cast<float>(raw_stats.mean_value),
                                             px, py, row.data());
                    row[8] = (*er_h)[idx] - (*raw_h)[idx]; // target 0: erosion delta (m)
                    row[9] = (*flow_h)[idx];               // target 1: hydraulic flow
                    patch_rows[split].push_back(row);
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

            // Rows are shuffled: a trainer that reads batches in order, or holds out the end of the file to watch its
            // loss, then sees every terrain of the split instead of the last one.
            for (std::size_t s = 0; s < 3; ++s) {
                std::vector<PatchRow>& rows = patch_rows[s];
                for (std::size_t i = rows.size(); i > 1; --i) {
                    const float pick = hash_unit_f32(base_seed, static_cast<uint32_t>(i), 29u + static_cast<uint32_t>(s));
                    std::swap(rows[i - 1u], rows[std::min(i - 1u, static_cast<std::size_t>(pick * static_cast<float>(i)))]);
                }
                patch_out[s].write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(PatchRow)));
                split_patches[s] = static_cast<uint32_t>(rows.size());
                patch_out[s].seekp(sizeof(uint32_t), std::ios::beg);
                patch_out[s].write(reinterpret_cast<const char*>(&split_patches[s]), sizeof(uint32_t));
                patch_out[s].close();
            }
            jsonl_out.close();
            if (!jsonl_out || !patch_out[0] || !patch_out[1] || !patch_out[2]) {
                res.error = "Failed writing the dataset (disk full?): " + path_to_utf8(root);
                return res;
            }

            const auto t1 = std::chrono::steady_clock::now();
            report->total_samples = count;
            report->total_training_patches = total_patches;
            report->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            report->manifest_path = path_to_utf8(root / "dataset_manifest.json");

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
                {"patches_bin", kPatchFiles[0]},
                {"val_patches_bin", kPatchFiles[1]},
                {"test_patches_bin", kPatchFiles[2]},
                {"train_patches", split_patches[0]},
                {"val_patches", split_patches[1]},
                {"test_patches", split_patches[2]},
                {"records_jsonl", "dataset.jsonl"},
                {"total_ms", report->total_ms},
            };
            std::ofstream manifest_out(root / "dataset_manifest.json");
            manifest_out << manifest.dump(2) << '\n';
            manifest_out.close();
            if (!manifest_out) {
                res.error = "Cannot write " + report->manifest_path;
                return res;
            }
            res.written_files.push_back(report->manifest_path);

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
            const std::filesystem::path model_file = path_from_utf8(mpath);
            const bool is_cynnl_file = (model_file.extension() == ".cynnl");

            const auto t0 = std::chrono::steady_clock::now();
            std::vector<float> out_buf(n, 0.0f);
            std::string model_name = path_to_utf8(model_file.stem());
            std::string task = param_str(node, "task", "erosion_surrogate");
            if (!is_known_task(task)) {
                res.error = "ai.neural_infer: unknown task '" + task + "' (erosion_surrogate, flow_predictor)";
                return res;
            }
            bool used_cynnl = false;

            if (is_cynnl_file) {
#ifdef SEEDXEL_HAS_CYNNL
                auto loaded = cynnl::CpuNetwork::load(model_file);
                if (!loaded) {
                    res.error = "CyNNL load failed for " + mpath + ": " + loaded.status().message;
                    return res;
                }
                const auto& net = loaded.value();
                const uint32_t in_dim = net.inputDim();
                const uint32_t out_dim = net.outputDim();
                if (in_dim == 0 || in_dim > kFeatureDim || out_dim == 0) {
                    res.error = "CyNNL model " + mpath + " reads " + std::to_string(in_dim) + " values and gives " + std::to_string(out_dim) +
                                ", but Seedxel provides 1 to " + std::to_string(kFeatureDim) + " features and needs one output";
                    return res;
                }
                const bool is_erosion = (task == "erosion_surrogate");
                // Blocks of rows: the feature batch of a large terrain would take gigabytes.
                const uint32_t rows = std::max(1u, 262144u / in_hf.width);
                std::vector<float> batch_in, batch_out;
                for (uint32_t y0 = 0; y0 < in_hf.height; y0 += rows) {
                    const uint32_t y1 = std::min(in_hf.height, y0 + rows);
                    const std::size_t count = static_cast<std::size_t>(y1 - y0) * in_hf.width;
                    batch_in.assign(count * in_dim, 0.0f);
                    batch_out.assign(count * out_dim, 0.0f);
                    parallel_for(y0, y1, 8, [&](std::size_t begin, std::size_t end) {
                        for (std::size_t y = begin; y < end; ++y) {
                            for (uint32_t x = 0; x < in_hf.width; ++x) {
                                float feat[kFeatureDim];
                                extract_terrain_features(*hcol, in_hf.width, in_hf.height, cs,
                                                         stats.min_value, stats.max_value,
                                                         static_cast<float>(stats.mean_value), x, static_cast<uint32_t>(y), feat);
                                std::copy(feat, feat + in_dim, batch_in.begin() + static_cast<std::ptrdiff_t>(((y - y0) * in_hf.width + x) * in_dim));
                            }
                        }
                    });
                    net.infer(batch_in, batch_out, static_cast<uint32_t>(count), true, cynnl::CpuPrecisionMode::Fp32, 0u);
                    for (std::size_t i = 0; i < count; ++i) {
                        const std::size_t idx = static_cast<std::size_t>(y0) * in_hf.width + i;
                        const float pred = batch_out[i * out_dim];
                        out_buf[idx] = is_erosion ? ((*hcol)[idx] + pred * strength) : std::max(0.0f, pred * strength);
                    }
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
                const bool is_erosion = (model.task == "erosion_surrogate");
                std::vector<NeuronActivation> activations(model.layers.size());
                for (std::size_t l = 0; l < activations.size(); ++l) parse_activation(model.layers[l].activation, activations[l]);

                parallel_for(0, in_hf.height, 4, [&](std::size_t begin, std::size_t end) {
                    std::vector<float> values, scratch;
                    for (std::size_t y = begin; y < end; ++y) {
                        values.resize(static_cast<std::size_t>(model.input_dim) * in_hf.width);
                        for (uint32_t x = 0; x < in_hf.width; ++x) {
                            float feat[kFeatureDim];
                            extract_terrain_features(*hcol, in_hf.width, in_hf.height, cs,
                                                     stats.min_value, stats.max_value,
                                                     static_cast<float>(stats.mean_value), x, static_cast<uint32_t>(y), feat);
                            for (uint32_t k = 0; k < model.input_dim; ++k) values[static_cast<std::size_t>(k) * in_hf.width + x] = feat[k];
                        }
                        evaluate_mlp(model, activations, in_hf.width, values, scratch);
                        for (uint32_t x = 0; x < in_hf.width; ++x) {
                            const std::size_t idx = y * in_hf.width + x;
                            const float pred = values[x];
                            out_buf[idx] = is_erosion ? ((*hcol)[idx] + pred * strength) : std::max(0.0f, pred * strength);
                        }
                    }
                });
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

            const std::filesystem::path model_file = path_from_utf8(out_path);
            if (const auto parent = model_file.parent_path(); !parent.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(parent, ec);
            }
            const auto save_st = net.save(model_file);
            if (!save_st.ok()) {
                res.error = "CyNNL save failed: " + save_st.message;
                return res;
            }
            res.written_files.push_back(out_path);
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
            nrep->model_name = path_to_utf8(model_file.stem());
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

    // 3. ai.generative_prompt_terrain (Prompt-conditioned terrain synthesis)
    registry.register_op({
        "ai.generative_prompt_terrain",
        "AI",
        "Prompt-conditioned terrain node: picks generation and erosion settings from a fixed table of keywords (alpine, volcanic, canyon, plateau, plain, dune...), on the Vulkan GPU when one is ready.",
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
        "Local Python, Diffusers, ONNX or HTTP worker supporting heightfield_superres, mesh_asset_gen (.glb), and texture_pbr_gen, with deterministic offline fallback. Super-resolution keeps the extent, the origin and every other layer of the input heightfield. The worker runs with an interpreter and a script allowed on this machine only, and is killed after timeout_s.",
        1,
        1,
        {
            {"task", "Task", "Generative task: heightfield_superres, mesh_asset_gen, or texture_pbr_gen", std::string("heightfield_superres")},
            {"backend", "Backend", "Execution backend: python_worker, onnx_external, http_local, or procedural_fallback", std::string("procedural_fallback")},
            {"prompt", "Prompt", "Text prompt conditioning the external generative model", std::string("haussmann limestone facade with ornate wrought-iron balcony")},
            {"model_path", "Model / Checkpoint Path", "Optional local .onnx, .safetensors, or HuggingFace model ID", std::string{}},
            {"endpoint_url", "HTTP Endpoint URL", "Local HTTP base URL serving /sdapi/v1/txt2img or /generate_glb", std::string("http://127.0.0.1:8188")},
            {"worker_script", "Python Worker Script", "Empty or default = the worker shipped with Seedxel. Otherwise a .py file inside a directory listed in SEEDXEL_SCRIPT_DIRS", std::string("scripts/genai_bridge/seedxel_genai_worker.py")},
            {"python_exe", "Python Executable", "Empty = auto. Otherwise a Python found in PATH, registered on this machine, or named by SEEDXEL_PYTHON", std::string{}},
            {"timeout_s", "Timeout (s)", "The worker and its child processes are killed after this delay", 300.0},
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

            if (task != "heightfield_superres" && task != "mesh_asset_gen" && task != "texture_pbr_gen") {
                res.error = "Unsupported ai.generative_bridge task: " + task + " (heightfield_superres, mesh_asset_gen, texture_pbr_gen)";
                return res;
            }
            if (backend == "http_local" && !endpoint_url.starts_with("http://") && !endpoint_url.starts_with("https://")) {
                res.error = "ai.generative_bridge: endpoint_url must start with http:// or https://";
                return res;
            }
            const bool wants_worker = backend != "procedural_fallback";
            std::string worker_notes;
            std::filesystem::path script_p, interpreter;
            bool can_run = false;
            if (wants_worker) {
                if (!resolve_script(worker_script, "seedxel_genai_worker.py", script_p, res.error)) return res;
                can_run = resolve_python(python_exe, interpreter, worker_notes);
                if (!can_run && !python_exe.empty()) { res.error = worker_notes; return res; }
            }

            std::error_code ec;
            std::optional<TemporaryDirectory> job; // Removed with everything in it when this call ends
            if (wants_worker || task != "heightfield_superres") {
                try {
                    job.emplace("seedxel_genai_job");
                } catch (const std::exception& e) {
                    res.error = std::string("Cannot create a worker directory: ") + e.what();
                    return res;
                }
            }
            const std::filesystem::path job_dir = job ? job->path() : std::filesystem::path();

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
                if (can_run &&
                    !io::write_exr_f32(path_to_utf8(in_hf_path), inputs[0].heightfield->width,
                                       inputs[0].heightfield->height, in_hcol->data(), &res.error)) return res;
            }

            bool worker_succeeded = false;
            std::string worker_backend_used = "procedural_fallback";

            if (can_run) {
                if (!std::filesystem::is_regular_file(script_p, ec)) {
                    worker_notes = "Worker script not found: " + path_to_utf8(script_p);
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
                        {"input_height_exr", has_input_hf ? path_to_utf8(in_hf_path) : ""},
                        {"output_height_exr", path_to_utf8(out_hf_path)},
                        {"output_mesh_glb", path_to_utf8(out_glb_path)},
                        {"output_texture_png", path_to_utf8(out_tex_path)},
                        {"response_json", path_to_utf8(resp_path)},
                    };
                    {
                        std::ofstream ro(req_path);
                        ro << req.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
                        ro.close();
                        if (!ro) { res.error = "Failed writing worker request"; return res; }
                    }

                    if (run_python(interpreter, script_p, {"--request", path_to_utf8(req_path)}, param_f64(node, "timeout_s", 300.0), worker_notes)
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
                const uint32_t sw = has_input_hf ? inputs[0].heightfield->width : 64u;
                const uint32_t sh = has_input_hf ? inputs[0].heightfield->height : 64u;
                uint32_t ow = 0, oh = 0;
                std::vector<float> out_h;
                bool loaded = false;
                if (worker_succeeded && std::filesystem::exists(out_hf_path, ec)) {
                    std::string herr;
                    loaded = io::read_heightfield_file(path_to_utf8(out_hf_path), ow, oh, out_h, &herr) && ow > 0 && oh > 0 &&
                             std::all_of(out_h.begin(), out_h.end(), [](float v) { return std::isfinite(v); });
                    if (!loaded) worker_notes = "Worker returned an unusable heightfield" + (herr.empty() ? std::string{} : ": " + herr);
                }
                if (!loaded) {
                    worker_backend_used = "procedural_fallback";
                    // Catmull-Rom upsampling plus relief below the input cell size, drawn from the seed and the prompt.
                    // The result is never smaller than the input; beyond 4096 samples the scale is reduced.
                    const double scale = std::min<double>(scale_f, std::max(1.0, 4096.0 / std::max(sw, sh)));
                    ow = static_cast<uint32_t>(std::lround(sw * scale));
                    oh = static_cast<uint32_t>(std::lround(sh * scale));
                    if (scale < scale_f) {
                        worker_notes += (worker_notes.empty() ? "" : "; ") + ("scale reduced to stay within 4096 samples: " + std::to_string(ow) + "x" + std::to_string(oh));
                    }
                    out_h = in_hcol ? resample_layer(*in_hcol, sw, sh, ow, oh, Resample::CatmullRom)
                                    : std::vector<float>(static_cast<std::size_t>(ow) * oh, 0.0f);
                    uint32_t noise_seed = hash_u32(seed ^ 0x5eedu);
                    for (const char c : prompt) noise_seed = hash_u32(noise_seed ^ static_cast<unsigned char>(c));
                    const float cell = has_input_hf ? inputs[0].heightfield->cell_size_x() : 1.0f;
                    const std::vector<float> base = out_h;
                    const float to_input_x = ow > 1u ? static_cast<float>(sw - 1u) / static_cast<float>(ow - 1u) : 0.0f;
                    const float to_input_y = oh > 1u ? static_cast<float>(sh - 1u) / static_cast<float>(oh - 1u) : 0.0f;
                    parallel_for(0, oh, 32, [&](std::size_t begin, std::size_t end) {
                        for (std::size_t y = begin; y < end; ++y) {
                            for (uint32_t x = 0; x < ow; ++x) {
                                // Steep ground is rough, flat ground stays usable.
                                const std::size_t xa = x > 0 ? x - 1u : 0u, xb = std::min<std::size_t>(ow - 1u, x + 1u);
                                const std::size_t ya = y > 0 ? y - 1u : 0u, yb = std::min<std::size_t>(oh - 1u, y + 1u);
                                const float gx = (base[y * ow + xb] - base[y * ow + xa]) / std::max(1e-3f, static_cast<float>(xb - xa) * to_input_x * cell);
                                const float gy = (base[yb * ow + x] - base[ya * ow + x]) / std::max(1e-3f, static_cast<float>(yb - ya) * to_input_y * cell);
                                const float rough = 0.02f + 0.12f * std::min(1.5f, std::sqrt(gx * gx + gy * gy));
                                const float u = static_cast<float>(x) * to_input_x, v = static_cast<float>(y) * to_input_y;
                                const float relief = value_noise(u * 0.9f, v * 0.9f, noise_seed) +
                                                     0.5f * value_noise(u * 1.9f, v * 1.9f, noise_seed + 1u) +
                                                     0.25f * value_noise(u * 3.9f, v * 3.9f, noise_seed + 2u);
                                out_h[y * ow + x] = base[y * ow + x] + relief * rough * cell;
                            }
                        }
                    });
                }
                auto hf = std::make_shared<Heightfield>();
                if (has_input_hf) {
                    const Heightfield& src = *inputs[0].heightfield;
                    hf->world_size_x = src.world_size_x;
                    hf->world_size_z = src.world_size_z;
                    hf->origin = src.origin;
                    for (const std::string& name : src.layer_names()) {
                        if (name == "height") continue;
                        auto col = resolve_heightfield_cpu(src, name, ctx, &res.pcie_download_bytes, &res.error);
                        if (!col) return res;
                        // Painted zones and densities hold codes that must not be blended.
                        const bool painted = name == "zone_paint" || name == "density_paint";
                        hf->set_layer(name, resample_layer(*col, sw, sh, ow, oh, painted ? Resample::Nearest : Resample::Bilinear));
                    }
                } else {
                    hf->world_size_x = 1000.0f;
                    hf->world_size_z = 1000.0f;
                }
                hf->width = ow;
                hf->height = oh;
                hf->set_layer("height", std::move(out_h));
                res.output.heightfield = std::move(hf);
            } else if (task == "mesh_asset_gen") {
                auto mesh = std::make_shared<PolyMesh>();
                bool loaded = false;
                if (worker_succeeded && std::filesystem::exists(out_glb_path, ec)) {
                    std::string merr;
                    loaded = io::read_mesh_universal(path_to_utf8(out_glb_path), *mesh, &merr);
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
                    if (!io::write_mesh_glb(path_to_utf8(out_glb_path), *mesh, &res.error)) return res;
                }
                std::filesystem::path kept;
                if (!keep_generated_file(out_glb_path, kept, res.error)) return res;
                res.written_files.push_back(path_to_utf8(kept));
                res.output.mesh = std::move(mesh);
                res.output.metadata["genai_output_glb"] = path_to_utf8(kept);
            } else {
                if (!worker_succeeded || !std::filesystem::exists(out_tex_path, ec)) {
                    worker_backend_used = "procedural_fallback";
                    // Synthesize deterministic 256x256 stone/facade PBR albedo texture PNG
                    // Stone courses whose tone varies block by block with the seed and the prompt.
                    uint32_t tone_seed = hash_u32(seed ^ 0x7e47u);
                    for (const char c : prompt) tone_seed = hash_u32(tone_seed ^ static_cast<unsigned char>(c));
                    const uint32_t tw = 256, th = 256;
                    std::vector<uint8_t> rgba(static_cast<std::size_t>(tw) * th * 4u, 255u);
                    for (uint32_t y = 0; y < th; ++y) {
                        for (uint32_t x = 0; x < tw; ++x) {
                            const float n1 = 0.5f + 0.5f * std::sin(static_cast<float>(x) * 0.09f) * std::cos(static_cast<float>(y) * 0.09f);
                            const bool mortar = ((y % 32) < 2) || (((x + (y / 32) * 32) % 64) < 2);
                            const uint32_t row = y / 32u;
                            const uint32_t block = ((x + row * 32u) % 256u) / 64u;
                            const float tone = 0.14f * (hash_unit_f32(tone_seed, row, block) - 0.5f) + 0.05f * (hash_unit_f32(tone_seed, x, y) - 0.5f);
                            const float v = mortar ? 0.55f : (0.78f + 0.12f * n1 + tone);
                            const std::size_t o = (static_cast<std::size_t>(y) * tw + x) * 4u;
                            rgba[o + 0] = static_cast<uint8_t>(std::clamp(v * 232.0f, 0.0f, 255.0f));
                            rgba[o + 1] = static_cast<uint8_t>(std::clamp(v * 222.0f, 0.0f, 255.0f));
                            rgba[o + 2] = static_cast<uint8_t>(std::clamp(v * 204.0f, 0.0f, 255.0f));
                            rgba[o + 3] = 255u;
                        }
                    }
                    if (!sx::write_png_rgba8(path_to_utf8(out_tex_path), tw, th, rgba.data(), &res.error)) return res;
                }
                std::filesystem::path kept;
                if (!keep_generated_file(out_tex_path, kept, res.error)) return res;
                res.written_files.push_back(path_to_utf8(kept));
                res.output.metadata["genai_output_texture"] = path_to_utf8(kept);
            }
            // The requested backend may work next time: a substitute is not kept in the cache.
            res.cacheable = !wants_worker || (worker_backend_used != "procedural_fallback" &&
                                              (backend == "python_worker" || worker_backend_used != "python_worker_glb_synth"));

            const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            auto report = std::make_shared<NeuralInferReport>();
            report->model_name = model_path.empty() ? ("genai_" + task) : path_to_utf8(path_from_utf8(model_path).filename());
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
            return io::file_mtime_token(param_str(node, "model_path")) + "|" + python_settings_token() + "|" +
                   script_token(param_str(node, "worker_script"), "seedxel_genai_worker.py");
        },
    });

    registry.register_op({
        "ai.train_external",
        "AI",
        "Train a terrain surrogate on ai.generate_dataset patches using the supplied Python trainer. "
        "Exports a .sxnn.json for ai.neural_infer and optionally an ONNX file with PyTorch. The trainer runs with an "
        "interpreter and a script allowed on this machine only, and is killed after timeout_s.",
        1, 1,
        {
            {"patches_bin", "Training patches", "training_patches.bin, or connect ai.generate_dataset", std::string{}},
            {"model_out", "Model", "Destination .sxnn.json path", std::string("terrain.sxnn.json")},
            {"onnx_out", "ONNX", "Optional ONNX path (requires PyTorch)", std::string{}},
            {"epochs", "Epochs", "Number of training passes", int64_t{80}},
            {"hidden", "Hidden units", "Width of the PyTorch network", int64_t{32}},
            {"python_exe", "Python executable", "Empty = auto. Otherwise a Python found in PATH, registered on this machine, or named by SEEDXEL_PYTHON", std::string{}},
            {"trainer_script", "Trainer", "Empty or default = the trainer shipped with Seedxel. Otherwise a .py file inside a directory listed in SEEDXEL_SCRIPT_DIRS",
                std::string("scripts/genai_bridge/train_seedxel_model.py")},
            {"timeout_s", "Timeout (s)", "The trainer and its child processes are killed after this delay", 3600.0},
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
            std::filesystem::path script, interpreter;
            if (!resolve_script(param_str(node, "trainer_script"), "train_seedxel_model.py", script, res.error) ||
                !resolve_python(param_str(node, "python_exe"), interpreter, res.error)) return res;
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path_from_utf8(patches), ec)) {
                res.error = "Training patches not found: " + patches;
                return res;
            }
            std::vector<std::string> args{
                "--patches", patches, "--out-sxnn", model,
                "--epochs", std::to_string(param_i64(node, "epochs", 80)),
                "--hidden", std::to_string(param_i64(node, "hidden", 32)),
            };
            if (!onnx.empty()) args.insert(args.end(), {"--out-onnx", onnx});
            if (!run_python(interpreter, script, args, param_f64(node, "timeout_s", 3600.0), res.error)) return res;
            NeuralModelSpec spec;
            if (!load_sxnn_model(model, spec, &res.error)) return res;
            res.written_files.push_back(model);
            if (!onnx.empty()) {
                if (!std::filesystem::is_regular_file(path_from_utf8(onnx), ec)) {
                    res.error = "The trainer did not write the ONNX file: " + onnx;
                    return res;
                }
                res.written_files.push_back(onnx);
            }
            res.output.metadata["trained_model"] = model;
            if (!onnx.empty()) res.output.metadata["trained_onnx"] = onnx;
            res.ok = true;
            return res;
        },
        [](const NodeInstance& node) {
            return io::file_mtime_token(param_str(node, "patches_bin")) + "|" + python_settings_token() + "|" +
                   script_token(param_str(node, "trainer_script"), "train_seedxel_model.py");
        },
    });
}

} // namespace sx::ops
