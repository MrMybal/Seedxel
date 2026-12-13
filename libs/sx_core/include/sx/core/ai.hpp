#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sx {

struct DatasetSampleInfo {
    uint32_t index = 0;
    uint32_t seed = 0;
    std::string split; // "train", "val", "test"
    std::string input_height_exr;
    std::string target_eroded_exr;
    std::string target_flow_exr;
    std::string target_slope_exr;
    std::string preview_png;
};

struct DatasetReport {
    std::string output_dir;
    std::string manifest_path;
    std::string patches_bin_path;
    uint32_t resolution = 0;
    std::size_t total_samples = 0;
    std::size_t train_count = 0;
    std::size_t val_count = 0;
    std::size_t test_count = 0;
    std::size_t total_training_patches = 0;
    double total_ms = 0.0;
    std::vector<DatasetSampleInfo> samples;

    bool empty() const { return total_samples == 0; }
};

struct NeuralLayerWeights {
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    std::string activation = "relu"; // "relu", "tanh", "linear"
    std::vector<float> weights;      // Row-major [out_dim * in_dim]
    std::vector<float> biases;       // [out_dim]
};

struct NeuralModelSpec {
    std::string name;
    std::string task = "erosion_surrogate"; // "erosion_surrogate" or "flow_predictor"
    uint32_t input_dim = 8;
    uint32_t output_dim = 1;
    double final_train_loss = 0.0;
    double final_val_loss = 0.0;
    uint32_t epochs = 0;
    std::vector<NeuralLayerWeights> layers;
};

struct NeuralInferReport {
    std::string model_name;
    std::string model_path;
    std::string task;
    std::string output_layer;
    double infer_ms = 0.0;
    double train_ms = 0.0;
    bool used_cynnl = false;
    bool used_gpu = false;
    std::size_t elements_processed = 0;
    std::vector<double> train_loss_history;
    std::vector<double> val_loss_history;

    bool empty() const { return model_name.empty(); }
};

} // namespace sx
