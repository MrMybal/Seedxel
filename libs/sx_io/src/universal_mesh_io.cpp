#include "mesh_util.hpp"

#include "sx/io/exchange.hpp"

namespace sx::io {

bool read_mesh_universal(const std::string& path, PolyMesh& out_mesh, std::string* error_out) {
    const std::string ext = detail::lower_extension(path);
    if (ext == ".glb") return read_mesh_glb(path, out_mesh, error_out);
    if (ext == ".obj") return read_mesh_obj(path, out_mesh, error_out);
    if (ext == ".fbx") return read_mesh_fbx(path, out_mesh, error_out);
    if (ext == ".usda" || ext == ".usd") return read_mesh_usda(path, out_mesh, error_out);
    if (ext == ".blend") return read_mesh_blend(path, out_mesh, error_out);
    if (error_out) {
        *error_out = "Unsupported mesh extension '" + ext +
                     "' (supported: .glb, .obj, .fbx, .usda, .blend; use inspect_uasset_header for .uasset/.uobject)";
    }
    return false;
}

bool write_mesh_universal(const std::string& path, const PolyMesh& mesh, std::string* error_out) {
    const std::string ext = detail::lower_extension(path);
    if (ext == ".glb") return write_mesh_glb(path, mesh, error_out);
    if (ext == ".obj") return write_mesh_obj(path, mesh, error_out);
    if (ext == ".usda" || ext == ".usd") return write_mesh_usda(path, mesh, error_out);
    if (error_out) {
        *error_out = "Unsupported export extension '" + ext + "' (supported: .glb, .obj, .usda)";
    }
    return false;
}

} // namespace sx::io
