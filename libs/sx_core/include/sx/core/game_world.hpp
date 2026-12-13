#pragma once

#include "sx/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sx {

enum class StreamingLayer : uint8_t {
    L0_Macro = 0,    // 512m+ cells: terrain chunks, HLODs, highways, landmarks
    L1_Meso = 1,     // 128m cells: building exteriors (PLA), streets, canopy trees (HISM)
    L2_Near = 2,     // 32m cells: street furniture, shrubs, rocks
    L3_Interior = 3, // Per-building / portal-gated: interior walls, stairs, furniture
    L4_MicroCm = 4,  // 16m cells (or runtime mask scatter): fallen leaves, puddles, clutter
};

struct SimplifiedCollider {
    uint32_t building_id = 0;
    std::string kind = "box";
    Vec3f center{0.0f, 0.0f, 0.0f};
    Vec3f half_extents{1.0f, 1.0f, 1.0f};
    float yaw_rad = 0.0f;
};

struct StreamingCell {
    StreamingLayer layer = StreamingLayer::L1_Meso;
    int32_t cell_x = 0;
    int32_t cell_z = 0;
    uint32_t building_id = 0; // Non-zero for L3_Interior cells
    float cell_size_m = 128.0f;
    float cull_distance_m = 1000.0f;
    std::string data_layer;
    Bounds3f bounds;
    std::size_t instance_count = 0;
    std::size_t unique_meshes = 0;
    std::size_t estimated_triangles = 0;
    float estimated_vram_mb = 0.0f;
    bool over_budget = false;
};

struct GameWorldPackage {
    bool budget_enabled = false;
    std::string micro_strategy = "runtime_mask"; // "cells" or "runtime_mask"
    std::vector<StreamingCell> cells;
    std::vector<SimplifiedCollider> simplified_colliders;
    std::size_t total_instances = 0;
    std::size_t total_buildings = 0;
    std::size_t total_interior_cells = 0;
    std::size_t over_budget_cells = 0;
    float max_cell_vram_mb = 0.0f;
    std::string export_dir;
    std::string manifest_path;

    bool empty() const { return cells.empty() && simplified_colliders.empty(); }
};

} // namespace sx
