#pragma once

#include "preview_slot.hpp"
#include "studio_document.hpp"

#include "sx/graph/graph.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sx::studio {

// One cook and/or one picture, computed away from the interface thread on copies of the document and of the view.
struct SceneJob {
    // Input
    bool cook = false;
    graph::Graph graph;
    GeometryContainer geometry; // shown as it is when `cook` is false
    graph::EvalContext context;
    const graph::OperatorRegistry* registry = nullptr;
    bool view_3d = true;
    uint32_t layer_view = 0; // 2D: see render_geometry_preview_rgba8
    viewport::Render3DOptions options;
    std::optional<uint32_t> destruction_frame;
    PreviewSlot target; // hidden slot, already at the size of the 3D picture
    std::string live_glb; // written after a successful cook when not empty

    // Output
    graph::CookReport report;
    TerrainHeights heights;
    viewport::Render3DStats stats;
    bool picture_ok = false;
    bool in_target = false;      // the picture is in `target`, else in `pixels`
    std::vector<uint8_t> pixels;
    uint32_t width = 0, height = 0;
    bool layer_on_gpu = false;
    double layer_ms = 0.0;
    std::size_t live_triangles = 0;
    std::string picture_error, live_error;

    void run();

private:
    void draw(const GeometryContainer& shown);
};

} // namespace sx::studio
