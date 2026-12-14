#pragma once

#include "sx/core/types.hpp"
#include "sx/core/world.hpp"
#include "sx/core/city.hpp"
#include "sx/core/game_world.hpp"
#include "sx/core/ai.hpp"
#include "sx/core/sdf.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sx {

enum class BufferResidency : uint8_t {
    CpuOnly = 0,
    GpuOnly = 1,
    Synced = 2,
    CpuDirty = 3,
    GpuDirty = 4,
};

// Opaque GPU buffer handle implemented by sx_gpu (keeps sx_core free of Vulkan headers).
class IGpuBuffer {
public:
    virtual ~IGpuBuffer() = default;
    virtual std::size_t byte_size() const = 0;
    virtual uint64_t handle_id() const = 0;
};

using GpuBufferPtr = std::shared_ptr<IGpuBuffer>;

// Copy-on-Write typed columns (SoA building blocks).
using FloatColumnPtr = std::shared_ptr<const std::vector<float>>;
using Vec2ColumnPtr = std::shared_ptr<const std::vector<Vec2f>>;
using Vec3ColumnPtr = std::shared_ptr<const std::vector<Vec3f>>;
using Uint32ColumnPtr = std::shared_ptr<const std::vector<uint32_t>>;

// Lazy CPU <-> GPU resident float buffer (CoW-friendly).
struct HybridFloatLayer {
    mutable FloatColumnPtr cpu;
    mutable GpuBufferPtr gpu;
    mutable BufferResidency residency = BufferResidency::CpuOnly;
    std::size_t element_count = 0;

    bool has_cpu() const {
        return cpu != nullptr &&
               (residency == BufferResidency::CpuOnly ||
                residency == BufferResidency::Synced ||
                residency == BufferResidency::CpuDirty);
    }

    bool has_gpu() const {
        return gpu != nullptr &&
               (residency == BufferResidency::GpuOnly ||
                residency == BufferResidency::Synced ||
                residency == BufferResidency::GpuDirty);
    }
};

struct HeightfieldStats {
    uint32_t width = 0;
    uint32_t height = 0;
    float min_value = 0.0f;
    float max_value = 0.0f;
    double mean_value = 0.0;
};

struct Heightfield {
    uint32_t width = 0;
    uint32_t height = 0;
    float world_size_x = 1024.0f;
    float world_size_z = 1024.0f;
    WorldPos origin{0.0, 0.0, 0.0};
    BufferResidency residency = BufferResidency::CpuOnly;

    // Named 2D float32 layers ("height", "mask", "slope", "curvature", "flow", "deposition", etc.)
    std::unordered_map<std::string, HybridFloatLayer> layers;

    bool empty() const { return width == 0 || height == 0 || layers.empty(); }
    FloatColumnPtr layer(const std::string& name) const;
    const HybridFloatLayer* hybrid_layer(const std::string& name) const;
    HybridFloatLayer* hybrid_layer_mut(const std::string& name);
    std::vector<std::string> layer_names() const;

    void set_layer(const std::string& name, std::vector<float> data);
    void set_gpu_layer(const std::string& name, GpuBufferPtr gpu_buf, std::size_t count);

    float cell_size_x() const { return width > 1 ? world_size_x / static_cast<float>(width - 1) : 1.0f; }
    float cell_size_z() const { return height > 1 ? world_size_z / static_cast<float>(height - 1) : 1.0f; }
    HeightfieldStats compute_stats(const std::string& layer_name = "height") const;
};

struct PointCloud {
    Vec3ColumnPtr positions;
    Vec3ColumnPtr normals;
    FloatColumnPtr pscale;
    Uint32ColumnPtr ids;
    std::unordered_map<std::string, FloatColumnPtr> float_attrs;
    BufferResidency residency = BufferResidency::CpuOnly;

    std::size_t count() const { return positions ? positions->size() : 0; }
    Bounds3f compute_bounds() const;
};

struct PolyMesh {
    Vec3ColumnPtr positions;
    Vec3ColumnPtr normals;
    Vec2ColumnPtr uvs;
    Vec3ColumnPtr colors; // Optional per-vertex linear RGB albedo (e.g. exterior vs interior fracture cuts, rebar)
    Uint32ColumnPtr indices;
    std::string material_name;
    BufferResidency residency = BufferResidency::CpuOnly;

    std::size_t vertex_count() const { return positions ? positions->size() : 0; }
    std::size_t triangle_count() const { return indices ? indices->size() / 3 : 0; }
    Bounds3f compute_bounds() const;
};

struct ModularSocket {
    std::string name;
    std::string socket_type; // e.g. WallLeft, WallRight, FloorTop, RoofSnap, DoorFrame
    Vec3f position{0.0f, 0.0f, 0.0f};
    Vec3f normal{0.0f, 0.0f, 1.0f};
};

struct ModularPieceDef {
    std::string id;
    std::string glb_path;
    Vec3f grid_size{4.0f, 3.0f, 0.5f};
    std::vector<std::string> tags;
    std::vector<ModularSocket> sockets;
    std::shared_ptr<const PolyMesh> loaded_mesh;
};

struct ModularKit {
    std::string name;
    std::string source_path;
    float base_grid_unit = 4.0f;
    float floor_height = 3.0f;
    std::vector<ModularPieceDef> pieces;
};

// Unified procedural data container flowing between DAG nodes (CoW-friendly).
struct GeometryContainer {
    std::shared_ptr<const Heightfield> heightfield;
    std::shared_ptr<const PointCloud> points;
    std::shared_ptr<const PolyMesh> mesh;
    std::shared_ptr<const ModularKit> modular_kit;
    std::shared_ptr<const CurveNetwork> curves;
    std::shared_ptr<const InstanceSet> instances;
    std::shared_ptr<const CityLayout> city;
    std::shared_ptr<const NavigationGraph> navigation;
    std::shared_ptr<const MicroDetailSet> micro_details;
    std::shared_ptr<const DestructionScene> destruction;
    std::shared_ptr<const GameWorldPackage> game_package;
    std::shared_ptr<const DatasetReport> dataset_report;
    std::shared_ptr<const NeuralInferReport> neural_report;
    std::shared_ptr<const SdfVolume> sdf;
    std::unordered_map<std::string, std::string> metadata;

    bool empty() const {
        return (!heightfield || heightfield->empty()) &&
               (!points || points->count() == 0) &&
               (!mesh || mesh->vertex_count() == 0) &&
               (!modular_kit || modular_kit->pieces.empty()) &&
               (!curves || curves->empty()) &&
               (!instances || instances->empty()) &&
               (!city || city->empty()) &&
               (!navigation || navigation->empty()) &&
               (!micro_details || micro_details->empty()) &&
               (!destruction || destruction->empty()) &&
               (!game_package || game_package->empty()) &&
               (!dataset_report || dataset_report->empty()) &&
               (!neural_report || neural_report->empty()) &&
               (!sdf || sdf->empty());
    }
};

} // namespace sx
