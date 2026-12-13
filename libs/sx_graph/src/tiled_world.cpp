#include "sx/graph/tiled_world.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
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
    if (cfg.tiles_x == 0 || cfg.tiles_y == 0 || cfg.tile_resolution < 16) {
        report.error = "Invalid TiledWorldConfig dimensions";
        return report;
    }

    if (cfg.export_exr && !cfg.output_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cfg.output_dir, ec);
    }

    const uint32_t padded_res = cfg.tile_resolution + 2u * cfg.halo_cells;
    const float cell_size = cfg.tile_world_size_m / static_cast<float>(cfg.tile_resolution - 1u);
    const float padded_world_size = cell_size * static_cast<float>(padded_res - 1u);
    const float halo_m = cell_size * static_cast<float>(cfg.halo_cells);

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
                    tile_graph.set_param(id, "origin_x", static_cast<double>(tile_ox - halo_m));
                    tile_graph.set_param(id, "origin_z", static_cast<double>(tile_oz - halo_m));
                }
            }

            const auto cook = tile_graph.cook_output(registry, ctx);
            if (!cook.ok || !cook.output.heightfield) {
                report.error = "Tile (" + std::to_string(tx) + "," + std::to_string(ty) + ") cook failed: " + cook.error;
                return report;
            }

            auto hcol = resolve_heightfield_cpu(*cook.output.heightfield, "height", ctx, nullptr, &report.error);
            if (!hcol) return report;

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
                    const uint32_t sx = x + cfg.halo_cells;
                    const uint32_t sy = y + cfg.halo_cells;
                    const float v = (*hcol)[static_cast<std::size_t>(sy) * padded_res + sx];
                    tr.cropped_heights[static_cast<std::size_t>(y) * cfg.tile_resolution + x] = v;
                    if (v < min_h) min_h = v;
                    if (v > max_h) max_h = v;
                }
            }
            tr.min_height = min_h;
            tr.max_height = max_h;

            if (cfg.export_exr && !cfg.output_dir.empty()) {
                const auto p = std::filesystem::path(cfg.output_dir) /
                               ("tile_" + std::to_string(tx) + "_" + std::to_string(ty) + ".exr");
                tr.exr_path = p.string();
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
            {"tile_world_size_m", cfg.tile_world_size_m},
            {"max_border_seam_error", report.max_border_seam_error},
            {"tiles", std::move(jtiles)},
        };
        const auto mpath = std::filesystem::path(cfg.output_dir) / "world_tiles.json";
        std::ofstream mout(mpath);
        mout << manifest.dump(2) << '\n';
        report.manifest_path = mpath.string();
    }

    report.ok = true;
    const auto t1 = std::chrono::steady_clock::now();
    report.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return report;
}

} // namespace sx::graph
