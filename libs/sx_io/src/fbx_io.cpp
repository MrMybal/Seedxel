#include "mesh_util.hpp"

#include "sx/core/file.hpp"
#include "sx/io/exchange.hpp"

#ifdef SEEDXEL_HAS_UFBX
#include <ufbx.h>
#endif

#include <utility>

namespace sx::io {

using namespace detail;

#ifndef SEEDXEL_HAS_UFBX

bool read_mesh_fbx(const std::string&, PolyMesh&, std::string* error_out) {
    if (error_out) *error_out = "FBX support requires Seedxel built with ufbx";
    return false;
}

#else

namespace {

Vec3f to_vec3f(const ufbx_vec3& v) {
    return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}

// Appends a per-corner attribute of `mesh` to `index`, which must cover every corner once any mesh of the file has
// the attribute.
template <class Attribute>
void append_index(std::vector<uint32_t>& index, bool& used, const Attribute& attribute, uint32_t base, uint32_t corner) {
    if (attribute.exists) used = true;
    index.push_back(attribute.exists ? base + attribute.indices.data[corner] : kNone);
}

} // namespace

bool read_mesh_fbx(const std::string& path, PolyMesh& out_mesh, std::string* error_out) {
    std::string bytes;
    if (!read_file(path, bytes, error_out)) return false;

    ufbx_load_opts opts{};
    opts.target_axes = ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0;
    opts.generate_missing_normals = true;
    ufbx_error err{};
    struct SceneHolder {
        ufbx_scene* scene;
        ~SceneHolder() { ufbx_free_scene(scene); }
    } holder{ufbx_load_memory(bytes.data(), bytes.size(), &opts, &err)};
    if (!holder.scene) {
        if (error_out) *error_out = std::string("ufbx failed to load FBX: ") + err.description.data;
        return false;
    }

    CornerMesh m;
    bool any_normal = false, any_uv = false, any_color = false;
    std::string material;
    std::vector<uint32_t> triangles(64);
    for (std::size_t ni = 0; ni < holder.scene->nodes.count; ++ni) {
        const ufbx_node* node = holder.scene->nodes.data[ni];
        if (!node || !node->mesh) continue;
        const ufbx_mesh& mesh = *node->mesh;
        if (material.empty() && mesh.materials.count > 0) material = mesh.materials.data[0]->name.data;

        const ufbx_matrix to_world = node->geometry_to_world;
        const ufbx_matrix normal_to_world = ufbx_matrix_for_normals(&to_world);
        const bool mirrored = ufbx_matrix_determinant(&to_world) < 0.0;

        const std::size_t total = m.positions.size() + mesh.vertex_position.values.count;
        if (total >= kNone || m.normals.size() + mesh.vertex_normal.values.count >= kNone) {
            if (error_out) *error_out = "FBX scene has too many vertices: " + path;
            return false;
        }
        const auto p0 = static_cast<uint32_t>(m.positions.size());
        const auto n0 = static_cast<uint32_t>(m.normals.size());
        const auto t0 = static_cast<uint32_t>(m.uvs.size());
        const auto c0 = static_cast<uint32_t>(m.colors.size());
        for (const ufbx_vec3& v : mesh.vertex_position.values)
            m.positions.push_back(to_vec3f(ufbx_transform_position(&to_world, v)));
        if (mesh.vertex_normal.exists) {
            for (const ufbx_vec3& v : mesh.vertex_normal.values)
                m.normals.push_back(unit_or_up(to_vec3f(ufbx_transform_direction(&normal_to_world, v))));
        }
        if (mesh.vertex_uv.exists) {
            for (const ufbx_vec2& v : mesh.vertex_uv.values)
                m.uvs.push_back({static_cast<float>(v.x), static_cast<float>(1.0 - v.y)});
        }
        if (mesh.vertex_color.exists) {
            for (const ufbx_vec4& v : mesh.vertex_color.values)
                m.colors.push_back({static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)});
        }

        for (const ufbx_face face : mesh.faces) {
            if (face.num_indices < 3) continue;
            const std::size_t needed = (std::size_t{face.num_indices} - 2) * 3;
            if (triangles.size() < needed) triangles.resize(needed);
            const std::size_t count = ufbx_triangulate_face(triangles.data(), triangles.size(), &mesh, face);
            for (std::size_t t = 0; t < count; ++t) {
                // A mirroring transform reverses the winding.
                if (mirrored) std::swap(triangles[t * 3 + 1], triangles[t * 3 + 2]);
                for (std::size_t k = 0; k < 3; ++k) {
                    const uint32_t corner = triangles[t * 3 + k];
                    m.position_index.push_back(p0 + mesh.vertex_position.indices.data[corner]);
                    append_index(m.normal_index, any_normal, mesh.vertex_normal, n0, corner);
                    append_index(m.uv_index, any_uv, mesh.vertex_uv, t0, corner);
                    append_index(m.color_index, any_color, mesh.vertex_color, c0, corner);
                }
            }
        }
    }
    if (m.position_index.empty()) {
        if (error_out) *error_out = "FBX scene contains no mesh geometry: " + path;
        return false;
    }
    if (!any_normal) m.normal_index.clear();
    if (!any_uv) m.uv_index.clear();
    if (!any_color) m.color_index.clear();
    out_mesh = weld(std::move(m));
    out_mesh.material_name = material.empty() ? file_stem(path) : material;
    return true;
}

#endif

} // namespace sx::io
