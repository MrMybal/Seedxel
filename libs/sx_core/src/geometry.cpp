#include "sx/core/geometry.hpp"

#include <algorithm>
#include <limits>

namespace sx {

FloatColumnPtr Heightfield::layer(const std::string& name) const {
    const auto it = layers.find(name);
    if (it == layers.end() || !it->second.has_cpu()) {
        return nullptr;
    }
    return it->second.cpu;
}

const HybridFloatLayer* Heightfield::hybrid_layer(const std::string& name) const {
    const auto it = layers.find(name);
    return it == layers.end() ? nullptr : &it->second;
}

HybridFloatLayer* Heightfield::hybrid_layer_mut(const std::string& name) {
    const auto it = layers.find(name);
    return it == layers.end() ? nullptr : &it->second;
}

std::vector<std::string> Heightfield::layer_names() const {
    std::vector<std::string> names;
    names.reserve(layers.size());
    for (const auto& [k, _] : layers) {
        names.push_back(k);
    }
    std::sort(names.begin(), names.end());
    return names;
}

void Heightfield::set_layer(const std::string& name, std::vector<float> data) {
    HybridFloatLayer h;
    h.element_count = data.size();
    h.cpu = std::make_shared<const std::vector<float>>(std::move(data));
    h.gpu.reset();
    h.residency = BufferResidency::CpuOnly;
    layers[name] = std::move(h);
}

void Heightfield::set_gpu_layer(const std::string& name, GpuBufferPtr gpu_buf, std::size_t count) {
    HybridFloatLayer h;
    h.element_count = count;
    h.cpu.reset();
    h.gpu = std::move(gpu_buf);
    h.residency = BufferResidency::GpuOnly;
    layers[name] = std::move(h);
    residency = BufferResidency::GpuOnly;
}

HeightfieldStats Heightfield::compute_stats(const std::string& layer_name) const {
    HeightfieldStats stats;
    stats.width = width;
    stats.height = height;
    auto col = layer(layer_name);
    if (!col || col->empty()) {
        return stats;
    }

    float min_v = std::numeric_limits<float>::infinity();
    float max_v = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for (float v : *col) {
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        sum += static_cast<double>(v);
    }
    stats.min_value = min_v;
    stats.max_value = max_v;
    stats.mean_value = sum / static_cast<double>(col->size());
    return stats;
}

Bounds3f PointCloud::compute_bounds() const {
    Bounds3f b;
    if (!positions) {
        return b;
    }
    for (const auto& p : *positions) {
        b.expand(p);
    }
    return b;
}

Bounds3f PolyMesh::compute_bounds() const {
    Bounds3f b;
    if (!positions) {
        return b;
    }
    for (const auto& p : *positions) {
        b.expand(p);
    }
    return b;
}

} // namespace sx
