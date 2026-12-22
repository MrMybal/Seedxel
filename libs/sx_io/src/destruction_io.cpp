#include "usda_io.hpp"

#include "sx/core/file.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/paths.hpp"
#include "sx/io/exchange.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>

namespace sx::io {

namespace {

struct Quat4f {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
};

Quat4f euler_xyz_to_quat(const Vec3f& r) {
    const float cx = std::cos(r.x * 0.5f), sx = std::sin(r.x * 0.5f);
    const float cy = std::cos(r.y * 0.5f), sy = std::sin(r.y * 0.5f);
    const float cz = std::cos(r.z * 0.5f), sz = std::sin(r.z * 0.5f);
    Quat4f q;
    q.w = cx * cy * cz + sx * sy * sz;
    q.x = sx * cy * cz - cx * sy * sz;
    q.y = cx * sy * cz + sx * cy * sz;
    q.z = cx * cy * sz - sx * sy * cz;
    const float l = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (l > 1e-6f) { q.x /= l; q.y /= l; q.z /= l; q.w /= l; }
    return q;
}

uint8_t pack_u8(float v01) {
    return static_cast<uint8_t>(std::clamp(v01, 0.0f, 1.0f) * 255.0f + 0.5f);
}

bool has_frames(const DestructionScene& scene) {
    return !scene.pieces.empty() && scene.sim_frames > 0 &&
           scene.frame_transforms.size() >= scene.pieces.size() * scene.sim_frames;
}

double frames_per_second(const DestructionScene& scene) {
    return scene.dt > 1e-5f ? 1.0 / static_cast<double>(scene.dt) : 60.0;
}

} // namespace

bool write_destruction_animated_usda(const std::string& path,
                                     const DestructionScene& scene,
                                     std::string* error_out) {
    if (!has_frames(scene)) {
        if (error_out) *error_out = "DestructionScene has no valid multi-frame transform cache";
        return false;
    }
    AtomicFile file;
    if (!file.open(path, error_out)) return false;
    TextWriter out(file);
    const std::size_t np = scene.pieces.size();
    constexpr float kRadToDeg = 57.2957795f;

    out << "#usda 1.0\n(\n"
        << "    defaultPrim = \"SeedxelDestruction\"\n"
        << "    upAxis = \"Y\"\n"
        << "    metersPerUnit = 1\n"
        << "    startTimeCode = 0\n"
        << "    endTimeCode = " << (scene.sim_frames - 1u) << "\n"
        << "    timeCodesPerSecond = " << frames_per_second(scene) << "\n"
        << ")\n\n"
        << "def Xform \"SeedxelDestruction\"\n{\n";
    for (std::size_t i = 0; i < np; ++i) {
        const auto& piece = scene.pieces[i];
        out << "    def Mesh \"Piece_" << i << "\"\n    {\n";
        out << "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateXYZ\"]\n";
        out << "        double3 xformOp:translate.timeSamples = {\n";
        for (uint32_t f = 0; f < scene.sim_frames; ++f) {
            const Vec3f& p = scene.frame_transforms[static_cast<std::size_t>(f) * np + i].pos;
            out << "            " << f << ": (" << p.x << ", " << p.y << ", " << p.z << "),\n";
        }
        out << "        }\n        float3 xformOp:rotateXYZ.timeSamples = {\n";
        for (uint32_t f = 0; f < scene.sim_frames; ++f) {
            const Vec3f r = scene.frame_transforms[static_cast<std::size_t>(f) * np + i].rot_rad * kRadToDeg;
            out << "            " << f << ": (" << r.x << ", " << r.y << ", " << r.z << "),\n";
        }
        out << "        }\n";
        if (!piece.local_positions.empty() && !piece.local_indices.empty()) {
            detail::write_usd_mesh_body(out, "        ", piece.local_positions, piece.local_indices, &piece.local_normals,
                                        &piece.local_uvs, &piece.local_colors);
        }
        out << "    }\n";
    }
    out << "}\n";
    out.flush();
    return file.commit(error_out);
}

bool write_destruction_vat_pack(const std::string& output_prefix,
                                const DestructionScene& scene,
                                VatExportResult* out_result,
                                std::string* error_out) {
    if (!has_frames(scene)) {
        if (error_out) *error_out = "DestructionScene has no valid multi-frame transform cache for VAT export";
        return false;
    }

    const uint32_t np = static_cast<uint32_t>(scene.pieces.size());
    const uint32_t nf = scene.sim_frames;
    const std::string pos_png = output_prefix + "_vat_pos.png";
    const std::string rot_png = output_prefix + "_vat_rot.png";
    const std::string meta_json = output_prefix + "_vat_meta.json";
    const std::string rest_glb = output_prefix + "_rest.glb";

    // 1. Compute tight delta-position bounds across all frames & pieces for 8-bit/channel VAT quantization
    Vec3f dmin{1e9f, 1e9f, 1e9f}, dmax{-1e9f, -1e9f, -1e9f};
    for (uint32_t f = 0; f < nf; ++f) {
        for (uint32_t i = 0; i < np; ++i) {
            const Vec3f d = scene.frame_transforms[static_cast<std::size_t>(f) * np + i].pos - scene.pieces[i].initial_pos;
            dmin.x = std::min(dmin.x, d.x); dmin.y = std::min(dmin.y, d.y); dmin.z = std::min(dmin.z, d.z);
            dmax.x = std::max(dmax.x, d.x); dmax.y = std::max(dmax.y, d.y); dmax.z = std::max(dmax.z, d.z);
        }
    }
    const Vec3f span{
        std::max(1e-3f, dmax.x - dmin.x),
        std::max(1e-3f, dmax.y - dmin.y),
        std::max(1e-3f, dmax.z - dmin.z),
    };

    // 2. Pack VAT Position & Quaternion Rotation RGBA8 textures (width = piece_count, height = frame_count)
    std::vector<uint8_t> pos_rgba(static_cast<std::size_t>(np) * nf * 4u, 0u);
    std::vector<uint8_t> rot_rgba(static_cast<std::size_t>(np) * nf * 4u, 0u);
    for (uint32_t f = 0; f < nf; ++f) {
        for (uint32_t i = 0; i < np; ++i) {
            const auto& tf = scene.frame_transforms[static_cast<std::size_t>(f) * np + i];
            const Vec3f d = tf.pos - scene.pieces[i].initial_pos;
            const std::size_t o = (static_cast<std::size_t>(f) * np + i) * 4u;
            pos_rgba[o + 0] = pack_u8((d.x - dmin.x) / span.x);
            pos_rgba[o + 1] = pack_u8((d.y - dmin.y) / span.y);
            pos_rgba[o + 2] = pack_u8((d.z - dmin.z) / span.z);
            pos_rgba[o + 3] = 255u;

            const Quat4f q = euler_xyz_to_quat(tf.rot_rad);
            rot_rgba[o + 0] = pack_u8(q.x * 0.5f + 0.5f);
            rot_rgba[o + 1] = pack_u8(q.y * 0.5f + 0.5f);
            rot_rgba[o + 2] = pack_u8(q.z * 0.5f + 0.5f);
            rot_rgba[o + 3] = pack_u8(q.w * 0.5f + 0.5f);
        }
    }
    if (!write_png_rgba8(pos_png, np, nf, pos_rgba.data(), error_out)) return false;
    if (!write_png_rgba8(rot_png, np, nf, rot_rgba.data(), error_out)) return false;

    // 3. Export Multi-Material Rest-Pose GLB (Exterior Facade vs Fractured Interior Cut material groups!)
    GlbMaterialGroup ext_grp;
    ext_grp.name = "SeedxelFractureExterior_" + scene.fracture_pattern;
    ext_grp.base_color[0] = 0.85f; ext_grp.base_color[1] = 0.83f; ext_grp.base_color[2] = 0.79f;
    ext_grp.roughness = 0.78f;

    GlbMaterialGroup int_grp;
    int_grp.name = "SeedxelFractureInteriorCut_" + scene.fracture_pattern;
    int_grp.base_color[0] = 0.62f; int_grp.base_color[1] = 0.60f; int_grp.base_color[2] = 0.57f;
    int_grp.roughness = 0.94f;

    for (uint32_t i = 0; i < np; ++i) {
        const auto& pc = scene.pieces[i];
        const float vat_u = (static_cast<float>(i) + 0.5f) / static_cast<float>(np);
        const std::size_t tc = pc.local_indices.size() / 3;
        for (std::size_t t = 0; t < tc; ++t) {
            const bool is_int = (t < pc.tri_is_interior.size()) ? (pc.tri_is_interior[t] != 0u) : false;
            GlbMaterialGroup& g = is_int ? int_grp : ext_grp;
            const uint32_t base = static_cast<uint32_t>(g.positions.size());
            const uint32_t* tri = &pc.local_indices[t * 3];
            if (std::max({tri[0], tri[1], tri[2]}) >= pc.local_positions.size()) continue;
            for (int k = 0; k < 3; ++k) {
                const uint32_t vi = tri[k];
                g.positions.push_back(pc.initial_pos + pc.local_positions[vi]);
                g.normals.push_back(vi < pc.local_normals.size() ? pc.local_normals[vi] : Vec3f{0, 1, 0});
                g.uvs.push_back({vat_u, (vi < pc.local_uvs.size()) ? pc.local_uvs[vi].y : 0.0f});
                g.colors.push_back(vi < pc.local_colors.size() ? pc.local_colors[vi] : Vec3f{0.75f, 0.73f, 0.70f});
                g.indices.push_back(base + static_cast<uint32_t>(k));
            }
        }
    }
    std::vector<GlbMaterialGroup> groups;
    if (!ext_grp.indices.empty()) groups.push_back(std::move(ext_grp));
    if (!int_grp.indices.empty()) groups.push_back(std::move(int_grp));
    if (!groups.empty()) {
        if (!write_multi_material_glb(rest_glb, groups, error_out)) return false;
    }

    // 4. Write UE5 VAT + Chaos Geometry Collection Metadata JSON
    auto vec = [](const Vec3f& v) { return nlohmann::ordered_json::array({v.x, v.y, v.z}); };
    auto file_name = [](const std::string& path) { return path_to_utf8(path_from_utf8(path).filename()); };
    nlohmann::ordered_json pieces = nlohmann::ordered_json::array();
    for (const auto& pc : scene.pieces) {
        pieces.push_back({{"id", pc.id},
                          {"material", pc.material},
                          {"level", pc.fracture_level},
                          {"release_frame", pc.dynamic_release_frame},
                          {"mass_kg", pc.mass_kg},
                          {"pivot", vec(pc.initial_pos)},
                          {"hull_vertices", pc.convex_hull_points.size()}});
    }
    const nlohmann::ordered_json meta{
        {"format", "SeedxelRBD_VAT_v1"},
        {"unreal_compatible", "UE5.5+ RigidBodyVAT & ChaosGeometryCollection"},
        {"fracture_pattern", scene.fracture_pattern},
        {"piece_count", np},
        {"frame_count", nf},
        {"fps", frames_per_second(scene)},
        {"impact_refracture_events", scene.impact_refracture_events},
        {"interior_cut_triangles", scene.interior_cut_triangles},
        {"rebar_bar_count", scene.rebar_bar_count},
        {"pos_bounds_min", vec(dmin)},
        {"pos_bounds_max", vec(dmax)},
        {"textures", {{"pos", file_name(pos_png)}, {"rot", file_name(rot_png)}}},
        {"rest_mesh", groups.empty() ? std::string{} : file_name(rest_glb)},
        {"pieces", std::move(pieces)},
    };
    if (!write_file(meta_json, meta.dump(1, ' ', false, nlohmann::ordered_json::error_handler_t::replace) + "\n", error_out))
        return false;

    if (out_result) {
        out_result->pos_texture_path = pos_png;
        out_result->rot_texture_path = rot_png;
        out_result->metadata_json_path = meta_json;
        out_result->rest_glb_path = rest_glb;
        out_result->piece_count = np;
        out_result->frame_count = nf;
    }
    return true;
}

} // namespace sx::io
