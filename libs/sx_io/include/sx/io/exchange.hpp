#pragma once

#include "sx/core/geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sx::io {

// Direct OpenEXR 32-bit float heightfield/mask I/O (compatible with Shaderixel 32-bit docs & Unreal).
bool write_exr_f32(const std::string& path,
                   uint32_t width,
                   uint32_t height,
                   const float* data,
                   std::string* error_out = nullptr);

bool read_exr_f32(const std::string& path,
                  uint32_t& out_width,
                  uint32_t& out_height,
                  std::vector<float>& out_data,
                  std::string* error_out = nullptr);

// Reads either .exr or .pfm 32-bit float heightfield based on file extension.
bool read_heightfield_file(const std::string& path,
                           uint32_t& out_width,
                           uint32_t& out_height,
                           std::vector<float>& out_data,
                           std::string* error_out = nullptr);

// Direct binary glTF 2.0 (.glb) reader & writer for MeshShade & Unreal Engine interoperability.
bool write_mesh_glb(const std::string& path,
                    const PolyMesh& mesh,
                    std::string* error_out = nullptr);

bool read_mesh_glb(const std::string& path,
                   PolyMesh& out_mesh,
                   std::string* error_out = nullptr);

// Wavefront OBJ (.obj) native reader & writer.
bool write_mesh_obj(const std::string& path,
                    const PolyMesh& mesh,
                    std::string* error_out = nullptr);

bool read_mesh_obj(const std::string& path,
                   PolyMesh& out_mesh,
                   std::string* error_out = nullptr);

// Autodesk FBX (.fbx) native reader (powered by ufbx, MIT).
bool read_mesh_fbx(const std::string& path,
                   PolyMesh& out_mesh,
                   std::string* error_out = nullptr);

// OpenUSD ASCII (.usda) lightweight reader & writer (Houdini / UE5 / Blender standard).
bool write_mesh_usda(const std::string& path,
                     const PolyMesh& mesh,
                     std::string* error_out = nullptr);

bool read_mesh_usda(const std::string& path,
                    PolyMesh& out_mesh,
                    std::string* error_out = nullptr);

// Blender (.blend) headless conversion via installed Blender CLI with automatic mtime cache.
bool read_mesh_blend(const std::string& path,
                     PolyMesh& out_mesh,
                     std::string* error_out = nullptr);

// Unreal Engine (.uasset / .uobject) native package header metadata inspector (zero UE install needed).
struct UAssetHeaderInfo {
    bool valid_ue_package = false;
    bool is_ue5 = false;
    int32_t legacy_file_version = 0;
    int32_t file_version_ue4 = 0;
    int32_t file_version_ue5 = 0;
    uint32_t name_count = 0;
    uint32_t export_count = 0;
    uint32_t import_count = 0;
    std::string folder_name;
    std::string soft_object_path; // Derived /Game/... Unreal SoftObjectPath
};

bool inspect_uasset_header(const std::string& path,
                           UAssetHeaderInfo& out_info,
                           std::string* error_out = nullptr);

// Universal mesh I/O auto-dispatching by extension (.glb, .obj, .fbx, .usda, .blend).
bool read_mesh_universal(const std::string& path,
                         PolyMesh& out_mesh,
                         std::string* error_out = nullptr);

bool write_mesh_universal(const std::string& path,
                          const PolyMesh& mesh,
                          std::string* error_out = nullptr);

// Converts a Heightfield into an indexed, smooth-normal, UV-mapped PolyMesh ready for MeshShade GLB.
std::shared_ptr<PolyMesh> heightfield_to_polymesh(const Heightfield& hf,
                                                  const std::vector<float>& heights,
                                                  uint32_t stride = 1);

// Reads/writes Modular Asset Kit manifests (.sxkit.json) referencing MeshShade GLB pieces.
bool load_modular_kit(const std::string& kit_json_path,
                      ModularKit& out_kit,
                      bool load_piece_meshes = true,
                      std::string* error_out = nullptr);

bool save_modular_kit(const std::string& kit_json_path,
                      const ModularKit& kit,
                      std::string* error_out = nullptr);

// Cross-platform file modification token & watcher for zero-friction hot-reload with Shaderixel & MeshShade.
std::string file_mtime_token(const std::string& path);

class FileWatcher {
public:
    void watch(const std::string& path);
    void unwatch(const std::string& path);
    void clear();
    // Returns list of watched file paths whose timestamp/size changed since last poll.
    std::vector<std::string> poll_changed();

private:
    std::unordered_map<std::string, std::string> tokens_;
};

} // namespace sx::io
