#include "scene_job.hpp"

#include "sx/gpu/vulkan_context.hpp"

namespace sx::studio {

void SceneJob::run() {
    if (cook) {
        report = graph.cook_output(*registry, context);
        if (!report.ok) return;
        geometry = report.output;
        if (geometry.heightfield && !geometry.heightfield->empty()) {
            const Heightfield& hf = *geometry.heightfield;
            heights = {graph::resolve_heightfield_cpu(hf, "height", context), hf.width, hf.height, hf.world_size_x, hf.world_size_z};
        }
    }
    GeometryContainer shown = geometry;
    if (view_3d && destruction_frame && shown.destruction) {
        if (auto mesh = destruction_frame_mesh(*shown.destruction, *destruction_frame, shown.mesh.get())) shown.mesh = std::move(mesh);
    }
    draw(shown);
    if (cook && !live_glb.empty()) {
        // Clients open the file as soon as they hear of it: it gets its name once complete.
        const std::string partial = live_glb + ".partial";
        if (viewport::Vulkan3DRenderer::export_scene_glb(geometry, context, partial, 2u, nullptr, &live_triangles, &live_error)) {
            std::error_code ec;
            std::filesystem::rename(path_from_utf8(partial), path_from_utf8(live_glb), ec);
            if (ec) live_error = ec.message();
        } else if (live_error.empty()) {
            live_error = "nothing to export";
        }
    }
}

void SceneJob::draw(const GeometryContainer& shown) {
    if (!view_3d) {
        picture_ok = graph::render_geometry_preview_rgba8(shown, context, width, height, pixels, &layer_on_gpu, &layer_ms,
                                                          &picture_error, layer_view);
        return;
    }
    width = options.width;
    height = options.height;
    const bool native = options.backend == viewport::RenderBackend::NativeVulkan || !viewport::Vulkan3DRenderer::is_cyveyl_available();
    if (native) {
        stats = viewport::Vulkan3DRenderer::render_scene_to_image(shown, context, options, target.image);
        in_target = picture_ok = stats.ok;
    } else {
        stats = viewport::Vulkan3DRenderer::render_scene_rgba8(shown, context, options, pixels);
        picture_ok = stats.ok;
        if (picture_ok) {
            in_target = target.upload(*context.gpu->shared_device(), pixels, &picture_error);
            picture_ok = in_target;
        }
    }
    if (picture_error.empty()) picture_error = stats.error;
}

} // namespace sx::studio
