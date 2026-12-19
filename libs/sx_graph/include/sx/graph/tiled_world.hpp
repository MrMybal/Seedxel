#pragma once

#include "sx/graph/graph.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sx::graph {

struct TiledWorldConfig {
    uint32_t tiles_x = 2;
    uint32_t tiles_y = 2;
    uint32_t tile_resolution = 256;
    uint32_t halo_cells = 16;      // minimum halo; widened automatically to cover erosion reach
    float tile_world_size_m = 1024.0f;
    std::string output_dir;
    bool export_exr = true;
};

struct TileResult {
    uint32_t tx = 0;
    uint32_t ty = 0;
    float origin_x = 0.0f;
    float origin_z = 0.0f;
    float min_height = 0.0f;
    float max_height = 0.0f;
    std::string exr_path;
    std::vector<float> cropped_heights;
};

struct TiledWorldReport {
    bool ok = false;
    uint32_t tiles_x = 0;
    uint32_t tiles_y = 0;
    uint32_t tile_resolution = 0;
    uint32_t effective_halo_cells = 0; // halo really cooked: at least the reach of the graph's erosion passes
    double total_ms = 0.0;
    float max_border_seam_error = 0.0f;
    std::string manifest_path;
    std::vector<TileResult> tiles;
    std::string error;
};

// Executes a terrain graph across a multi-tile macro world with halo overlap and seam cropping,
// exporting World Partition-ready EXR tiles + world_tiles.json manifest.
TiledWorldReport execute_tiled_world(const Graph& template_graph,
                                     const OperatorRegistry& registry,
                                     const EvalContext& ctx,
                                     const TiledWorldConfig& cfg);

} // namespace sx::graph
