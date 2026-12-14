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

struct GlbMaterialGroup {
    std::string name;
    float base_color[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float metallic = 0.0f;
    float roughness = 0.8f;
    float emissive[3] = {0.0f, 0.0f, 0.0f};
    std::vector<Vec3f> positions;
    std::vector<Vec3f> normals;
    std::vector<Vec2f> uvs;
    std::vector<Vec3f> colors; // Linear RGB vertex colors (COLOR_0)
    std::vector<uint32_t> indices;
    std::vector<uint8_t> albedo_png; // Optional embedded PNG baseColorTexture
    std::vector<uint8_t> normal_png; // Optional embedded PNG tangent-space normalTexture
};

// Synthesizes crisp procedural PBR Albedo + Tangent-Space Normal PNG textures ("asphalt", "masonry", "glass", "roof", "concrete").
bool synthesize_procedural_pbr_pngs(const std::string& material_preset,
                                    uint32_t size,
                                    std::vector<uint8_t>& out_albedo_png,
                                    std::vector<uint8_t>& out_normal_png);

// Multi-material PBR glTF 2.0 (.glb) exporter (named materials + COLOR_0 vertex colors for UE5/Blender/MeshShade).
bool write_multi_material_glb(const std::string& path,
                              const std::vector<GlbMaterialGroup>& groups,
                              std::string* error_out = nullptr);

struct GlbSceneInfo {
    std::vector<std::string> material_slots;
    std::size_t embedded_images = 0;
    std::size_t textures = 0;
};

// Inspect the glTF JSON chunk without loading vertex or texture buffers.
bool inspect_scene_glb(const std::string& path, GlbSceneInfo& info, std::string* error_out = nullptr);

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

// Animated OpenUSD (.usda TimeSamples) writer for DestructionScene multi-frame rigid-body playback (Houdini / UE5 / Blender).
bool write_destruction_animated_usda(const std::string& path,
                                     const DestructionScene& scene,
                                     std::string* error_out = nullptr);

struct VatExportResult {
    std::string pos_texture_path;
    std::string rot_texture_path;
    std::string metadata_json_path;
    std::string rest_glb_path;
    uint32_t piece_count = 0;
    uint32_t frame_count = 0;
};

// Exports a UE5 Rigid-Body VAT (Vertex Animation Texture) + Chaos Convex Hull JSON + Multi-Material Rest GLB pack.
bool write_destruction_vat_pack(const std::string& output_prefix,
                                const DestructionScene& scene,
                                VatExportResult* out_result = nullptr,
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

// Reads/writes Modular Asset Kit manifests (.sxkit.json) or scans an asset folder (.glb/.fbx/.obj/.usda/.blend).
bool load_modular_kit(const std::string& kit_json_path,
                      ModularKit& out_kit,
                      bool load_piece_meshes = true,
                      std::string* error_out = nullptr);

bool load_modular_kit_directory(const std::string& directory_path,
                                ModularKit& out_kit,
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
