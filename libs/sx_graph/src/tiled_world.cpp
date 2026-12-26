#include "sx/graph/tiled_world.hpp"
#include "sx/core/file.hpp"
#include "sx/core/paths.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>

namespace sx::graph {

TiledWorldReport execute_tiled_world(const Graph& template_graph,
                                     const OperatorRegistry& registry,
                                     const EvalContext& ctx,
                                     const TiledWorldConfig& cfg) {
    TiledWorldReport report;
    report.tiles_x = cfg.tiles_x;
    report.tiles_y = cfg.tiles_y;
    report.tile_resolution = cfg.tile_resolution;

    const auto t0 = std::chrono::steady_clock::now();
    // The configuration comes straight from MCP / Python callers: validate everything that sizes a buffer.
    constexpr uint32_t kMaxTilesPerAxis = 256u;
    constexpr uint32_t kMaxPaddedResolution = 4096u; // terrain.generate_gpu clamps width/height to this
    constexpr uint64_t kMaxTotalCells = uint64_t{1} << 28; // 1 GiB of cropped float heights
    if (cfg.tiles_x == 0 || cfg.tiles_y == 0 || cfg.tile_resolution < 16) {
        report.error = "Invalid TiledWorldConfig dimensions";
        return report;
    }
    if (cfg.tiles_x > kMaxTilesPerAxis || cfg.tiles_y > kMaxTilesPerAxis) {
        report.error = "TiledWorldConfig: at most " + std::to_string(kMaxTilesPerAxis) + " tiles per axis";
        return report;
    }
    if (cfg.tile_resolution > kMaxPaddedResolution || cfg.halo_cells > kMaxPaddedResolution ||
        cfg.tile_resolution + 2u * cfg.halo_cells > kMaxPaddedResolution) {
        report.error = "TiledWorldConfig: tile_resolution + 2 * halo_cells must not exceed " +
                       std::to_string(kMaxPaddedResolution) + " (got " + std::to_string(cfg.tile_resolution) +
                       " + 2 * " + std::to_string(cfg.halo_cells) + ")";
        return report;
    }
    if (!std::isfinite(cfg.tile_world_size_m) || cfg.tile_world_size_m < 1.0f || cfg.tile_world_size_m > 1.0e7f) {
        report.error = "TiledWorldConfig: tile_world_size_m must be a finite size between 1 m and 1e7 m";
        return report;
    }
    const uint64_t total_cells = static_cast<uint64_t>(cfg.tiles_x) * cfg.tiles_y *
                                 static_cast<uint64_t>(cfg.tile_resolution) * cfg.tile_resolution;
    if (total_cells > kMaxTotalCells) {
        report.error = "TiledWorldConfig: tiles_x * tiles_y * tile_resolution^2 exceeds the " +
                       std::to_string(kMaxTotalCells) + " cell budget";
        return report;
    }

    // Tiling works by re-targeting the terrain source of each tile (resolution, origin, span).
    // A graph without such a source would cook the same field for every tile and could not be cropped.
    bool has_terrain_source = false;
    // Erosion is not local: a thermal pass looks one cell away, a hydraulic pass routes water and
    // sediment from neighbours whose own routing depends on their neighbours (two cells), plus one
    // settling pass. Two tiles only agree on their shared border if the halo covers that reach.
    uint64_t erosion_reach = 0;
    for (const auto& [id, node] : template_graph.nodes()) {
        (void)id;
        if (node.type == "terrain.generate_gpu") has_terrain_source = true;
        if (node.type == "terrain.erode_gpu") {
            const uint64_t thermal = static_cast<uint64_t>(std::clamp<int64_t>(param_i64(node, "thermal_iterations", 30), 0, 500));
            const uint64_t hydraulic = static_cast<uint64_t>(std::clamp<int64_t>(param_i64(node, "hydraulic_iterations", 40), 0, 500));
            erosion_reach += thermal + (hydraulic > 0 ? 2u * hydraulic + 2u : 0u);
        }
        if (node.type == "terrain.remap") {
            // In automatic mode the remap normalises by the min/max of the heightfield it is given, i.e.
            // of each tile separately: neighbouring tiles would be shaped by different curves.
            if (!(param_f64(node, "input_max", 0.0) > param_f64(node, "input_min", 0.0))) {
                report.error = "Tiled cook: terrain.remap node '" + node.name + "' normalises by the height range of "
                               "each tile, which breaks tile borders. Set its input_min / input_max to a fixed range.";
                return report;
            }
        }
    }
    if (!has_terrain_source) {
        report.error = "Tiled cook needs a terrain.generate_gpu node in the graph: it is the node re-targeted "
                       "per tile (size, origin, world span)";
        return report;
    }

    const auto output_dir = path_from_utf8(cfg.output_dir);
    if (cfg.export_exr && !output_dir.empty()) {
        // Found out now rather than after cooking the first tile.
        std::error_code ec, ec_check;
        std::filesystem::create_directories(output_dir, ec);
        if (ec && !std::filesystem::is_directory(output_dir, ec_check)) {
            report.error = "Cannot create the tile folder '" + cfg.output_dir + "': " + ec.message();
            return report;
        }
    }

    // Widen the halo to the erosion reach (plus a small margin), as far as the padded tile still fits.
    const uint32_t max_halo = (kMaxPaddedResolution - cfg.tile_resolution) / 2u;
    const uint32_t wanted_halo = static_cast<uint32_t>(std::min<uint64_t>(erosion_reach > 0 ? erosion_reach + 2u : 0u, max_halo));
    const uint32_t halo_cells = std::max(cfg.halo_cells, wanted_halo);
    report.effective_halo_cells = halo_cells;

    const uint32_t padded_res = cfg.tile_resolution + 2u * halo_cells;
    const float cell_size = cfg.tile_world_size_m / static_cast<float>(cfg.tile_resolution - 1u);
    const float padded_world_size = cell_size * static_cast<float>(padded_res - 1u);

    report.tiles.reserve(static_cast<std::size_t>(cfg.tiles_x) * cfg.tiles_y);

    for (uint32_t ty = 0; ty < cfg.tiles_y; ++ty) {
        for (uint32_t tx = 0; tx < cfg.tiles_x; ++tx) {
            Graph tile_graph = template_graph;
            tile_graph.clear_cache();

            const float tile_ox = static_cast<float>(tx) * cfg.tile_world_size_m;
            const float tile_oz = static_cast<float>(ty) * cfg.tile_world_size_m;

            for (const auto& [id, node] : tile_graph.nodes()) {
                if (node.type == "terrain.generate_gpu") {
                    tile_graph.set_param(id, "width", static_cast<int64_t>(padded_res));
                    tile_graph.set_param(id, "height", static_cast<int64_t>(padded_res));
                    tile_graph.set_param(id, "world_size", static_cast<double>(padded_world_size));
                    tile_graph.set_param(id, "ref_world_size", static_cast<double>(cfg.tile_world_size_m));
                    // Address the shared world lattice with integers: tile (tx, ty) starts at cell
                    // tx * (R - 1) - halo. Positions computed from "origin in metres + u * span" differ by
                    // rounding from one tile to the next, and erosion amplifies such differences.
                    tile_graph.set_param(id, "origin_x", 0.0);
                    tile_graph.set_param(id, "origin_z", 0.0);
                    tile_graph.set_param(id, "origin_cell_x", static_cast<int64_t>(tx) * static_cast<int64_t>(cfg.tile_resolution - 1u) - static_cast<int64_t>(halo_cells));
                    tile_graph.set_param(id, "origin_cell_z", static_cast<int64_t>(ty) * static_cast<int64_t>(cfg.tile_resolution - 1u) - static_cast<int64_t>(halo_cells));
                }
            }

            const auto cook = tile_graph.cook_output(registry, ctx);
            if (!cook.ok || !cook.output.heightfield) {
                report.error = "Tile (" + std::to_string(tx) + "," + std::to_string(ty) + ") cook failed: " + cook.error;
                return report;
            }

            const Heightfield& tile_hf = *cook.output.heightfield;
            auto hcol = resolve_heightfield_cpu(tile_hf, "height", ctx, nullptr, &report.error);
            if (!hcol) {
                if (report.error.empty()) report.error = "Tile height layer could not be resolved";
                return report;
            }
            // The crop below indexes a padded_res x padded_res field. A downstream node that resamples,
            // imports or replaces the heightfield would otherwise make it read out of bounds.
            if (tile_hf.width != padded_res || tile_hf.height != padded_res ||
                hcol->size() < static_cast<std::size_t>(padded_res) * padded_res) {
                report.error = "Tile (" + std::to_string(tx) + "," + std::to_string(ty) + ") output is " +
                               std::to_string(tile_hf.width) + "x" + std::to_string(tile_hf.height) +
                               " but the tiled cook expects " + std::to_string(padded_res) + "x" +
                               std::to_string(padded_res) + " (tile_resolution + 2 * halo); the graph output "
                               "must keep the resolution of its terrain.generate_gpu source";
                return report;
            }

            TileResult tr;
            tr.tx = tx;
            tr.ty = ty;
            tr.origin_x = tile_ox;
            tr.origin_z = tile_oz;
            tr.cropped_heights.resize(static_cast<std::size_t>(cfg.tile_resolution) * cfg.tile_resolution);

            float min_h = std::numeric_limits<float>::infinity();
            float max_h = -std::numeric_limits<float>::infinity();
            for (uint32_t y = 0; y < cfg.tile_resolution; ++y) {
                for (uint32_t x = 0; x < cfg.tile_resolution; ++x) {
                    const uint32_t sx = x + halo_cells;
                    const uint32_t sy = y + halo_cells;
                    const float v = (*hcol)[static_cast<std::size_t>(sy) * padded_res + sx];
                    tr.cropped_heights[static_cast<std::size_t>(y) * cfg.tile_resolution + x] = v;
                    if (v < min_h) min_h = v;
                    if (v > max_h) max_h = v;
                }
            }
            tr.min_height = min_h;
            tr.max_height = max_h;

            if (cfg.export_exr && !cfg.output_dir.empty()) {
                tr.exr_path = path_to_utf8(output_dir / ("tile_" + std::to_string(tx) + "_" + std::to_string(ty) + ".exr"));
                if (!io::write_exr_f32(tr.exr_path, cfg.tile_resolution, cfg.tile_resolution,
                                       tr.cropped_heights.data(), &report.error)) {
                    return report;
                }
            }

            report.tiles.push_back(std::move(tr));
        }
    }

    // Measure exact seam error across all horizontal & vertical shared tile borders!
    float max_seam = 0.0f;
    auto tile_at = [&](uint32_t tx, uint32_t ty) -> const TileResult& {
        return report.tiles[static_cast<std::size_t>(ty) * cfg.tiles_x + tx];
    };
    const uint32_t R = cfg.tile_resolution;
    for (uint32_t ty = 0; ty < cfg.tiles_y; ++ty) {
        for (uint32_t tx = 0; tx + 1u < cfg.tiles_x; ++tx) {
            const auto& L = tile_at(tx, ty);
            const auto& Rg = tile_at(tx + 1u, ty);
            for (uint32_t y = 0; y < R; ++y) {
                const float a = L.cropped_heights[static_cast<std::size_t>(y) * R + (R - 1u)];
                const float b = Rg.cropped_heights[static_cast<std::size_t>(y) * R + 0u];
                max_seam = std::max(max_seam, std::abs(a - b));
            }
        }
    }
    for (uint32_t ty = 0; ty + 1u < cfg.tiles_y; ++ty) {
        for (uint32_t tx = 0; tx < cfg.tiles_x; ++tx) {
            const auto& T = tile_at(tx, ty);
            const auto& B = tile_at(tx, ty + 1u);
            for (uint32_t x = 0; x < R; ++x) {
                const float a = T.cropped_heights[static_cast<std::size_t>(R - 1u) * R + x];
                const float b = B.cropped_heights[static_cast<std::size_t>(0u) * R + x];
                max_seam = std::max(max_seam, std::abs(a - b));
            }
        }
    }
    report.max_border_seam_error = max_seam;

    if (cfg.export_exr && !cfg.output_dir.empty()) {
        nlohmann::json jtiles = nlohmann::json::array();
        for (const auto& t : report.tiles) {
            jtiles.push_back({
                {"tx", t.tx}, {"ty", t.ty},
                {"origin_x", t.origin_x}, {"origin_z", t.origin_z},
                {"min_height", t.min_height}, {"max_height", t.max_height},
                {"exr", t.exr_path},
            });
        }
        nlohmann::json manifest{
            {"schema", "seedxel.tiled_world.v1"},
            {"tiles_x", cfg.tiles_x},
            {"tiles_y", cfg.tiles_y},
            {"tile_resolution", cfg.tile_resolution},
            {"halo_cells", cfg.halo_cells},
            {"effective_halo_cells", report.effective_halo_cells},
            {"tile_world_size_m", cfg.tile_world_size_m},
            {"max_border_seam_error", report.max_border_seam_error},
            {"tiles", std::move(jtiles)},
        };
        const std::string manifest_path = path_to_utf8(output_dir / "world_tiles.json");
        std::string error;
        if (!write_file(manifest_path, manifest.dump(2) + '\n', &error)) {
            report.error = "Could not write tiled world manifest: " + error;
            return report;
        }
        report.manifest_path = manifest_path;
    }

    report.ok = true;
    const auto t1 = std::chrono::steady_clock::now();
    report.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return report;
}

} // namespace sx::graph
