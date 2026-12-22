#pragma once

#include "sx/graph/graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sx::ops {

// Registers the macro-world operators: roads.*, foliage.ecosystem / forest / generate_tree / ivy_climb, water.*, biome.*,
// terrain.geology_strata / bedrock_erosion_and_waterfalls / splatmaps, world.generate_countryside and edit.*.
void register_world_operators(graph::OperatorRegistry& registry);

// Header-only validation / sampling helpers shared by the world operator translation units.
// Node parameters arrive from JSON graph files and MCP agents, so every value is treated as untrusted.
namespace world_detail {

inline double finite_or(double v, double fallback) {
    return std::isfinite(v) ? v : fallback;
}

// Float parameter: non-finite values fall back to the default, then the value is clamped to [lo, hi] (lo <= hi).
inline float param_f32(const graph::NodeInstance& node, const std::string& name, double fallback, double lo, double hi) {
    return static_cast<float>(std::clamp(finite_or(graph::param_f64(node, name, fallback), fallback), lo, hi));
}

// 64-bit seed folded into 32 bits. Seeds in [0, 2^32) keep their value (hash_u32(0) == 0), while seeds that only
// differ in the upper 32 bits no longer collapse onto the same stream.
inline uint32_t param_seed(const graph::NodeInstance& node, const std::string& name, int64_t fallback) {
    const uint64_t s = static_cast<uint64_t>(graph::param_i64(node, name, fallback));
    const uint32_t lo = static_cast<uint32_t>(s & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>(s >> 32);
    return lo ^ hash_u32(hi);
}

// Cell size that is always safe to divide by (degenerate / non-finite world sizes fall back to 1 m).
inline float safe_cell(float c) {
    return (std::isfinite(c) && c > 1e-6f) ? c : 1.0f;
}

// "height" layer on the CPU with a verified element count. Sets res.error and returns nullptr on failure.
inline FloatColumnPtr required_height(const Heightfield& hf, const graph::EvalContext& ctx, graph::OpResult& res) {
    auto col = graph::resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
    if (!col) return nullptr;
    if (col->size() != static_cast<std::size_t>(hf.width) * hf.height) {
        res.error = "Heightfield 'height' layer size does not match width * height";
        return nullptr;
    }
    return col;
}

// Optional layer resolved through the CPU mirror (downloads GPU-resident layers such as slope / flow / curvature),
// so the result never depends on which node happened to read the layer back earlier in the session.
// Returns nullptr when the layer is absent, cannot be read back, or has an unexpected element count.
inline FloatColumnPtr optional_layer(const Heightfield& hf,
                                     const std::string& name,
                                     const graph::EvalContext& ctx,
                                     uint64_t* pcie_download_bytes_out = nullptr) {
    if (!hf.hybrid_layer(name)) return nullptr;
    auto col = graph::resolve_heightfield_cpu(hf, name, ctx, pcie_download_bytes_out);
    if (!col || col->size() != static_cast<std::size_t>(hf.width) * hf.height) return nullptr;
    return col;
}

// Bilinear sample at continuous grid coordinates (fx in [0, w-1], fy in [0, h-1]; clamped, NaN-safe).
// Requires w >= 1, h >= 1 and data.size() >= w * h.
inline float bilinear_grid(const std::vector<float>& data, uint32_t w, uint32_t h, float fx, float fy) {
    const float max_x = static_cast<float>(w - 1u);
    const float max_y = static_cast<float>(h - 1u);
    fx = (fx == fx) ? std::clamp(fx, 0.0f, max_x) : 0.0f;
    fy = (fy == fy) ? std::clamp(fy, 0.0f, max_y) : 0.0f;
    const uint32_t x0 = std::min(static_cast<uint32_t>(fx), w - 1u);
    const uint32_t y0 = std::min(static_cast<uint32_t>(fy), h - 1u);
    const uint32_t x1 = std::min(x0 + 1u, w - 1u);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float h00 = data[static_cast<std::size_t>(y0) * w + x0];
    const float h10 = data[static_cast<std::size_t>(y0) * w + x1];
    const float h01 = data[static_cast<std::size_t>(y1) * w + x0];
    const float h11 = data[static_cast<std::size_t>(y1) * w + x1];
    const float a = h00 + (h10 - h00) * tx;
    const float b = h01 + (h11 - h01) * tx;
    return a + (b - a) * ty;
}

// Converts a (possibly huge or NaN) floating-point grid coordinate into an index clamped to [lo, hi] (lo <= hi).
inline int32_t clamp_index(double v, int32_t lo, int32_t hi) {
    if (!(v == v)) return lo;
    return static_cast<int32_t>(std::clamp(v, static_cast<double>(lo), static_cast<double>(hi)));
}

// Non-throwing JSON accessors for user-authored stroke / control-point objects.
inline float json_f32(const nlohmann::json& obj, const char* key, float fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number()) return fallback;
    const double v = it->get<double>();
    return std::isfinite(v) ? static_cast<float>(std::clamp(v, -1.0e9, 1.0e9)) : fallback;
}

inline std::string json_str(const nlohmann::json& obj, const char* key, const std::string& fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_string()) return fallback;
    return it->get<std::string>();
}

} // namespace world_detail

} // namespace sx::ops
