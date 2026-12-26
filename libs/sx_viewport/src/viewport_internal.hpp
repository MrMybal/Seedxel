#pragma once

#include "sx/viewport/renderer_3d.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sx::viewport::detail {

struct Vertex3D {
    float px, py, pz;
    float nx, ny, nz;
    float r, g, b;
    // mat_id: 0=terrain, 1=road, 2=sidewalk, 3=masonry_facade, 4=glass_tower, 5=roof, 6=water, 7=foliage,
    // 8=sdf/ruins, 9=lamp, 10=intersection, 11=vehicle, 12=neon, 13=interior surface (u = night light level)
    float u, v, mat_id;
};

inline constexpr float kInteriorMaterial = 13.0f;
// Plain painted or raw surface showing its vertex colour.
inline constexpr float kObjectMaterial = 14.0f;

// Mirrors InstanceData in viewport_3d.slang, shadow_depth.slang and instance_cull.slang.
struct alignas(16) InstanceData {
    float px, py, pz, yaw;
    float sx, sy, sz;    // local scale, applied before the tilt
    uint32_t prototype;  // index into SceneMesh::prototypes
    float r, g, b;       // multiplies the vertex colour
    float sway;          // 0 = rigid, 1 = bends fully in the wind
    float tilt_x, tilt_z, pad0, pad1;
};
static_assert(sizeof(InstanceData) == 64);

// Local direction or already scaled position -> world orientation: about X, then about Z, then the yaw
// (same convention as BuildingSpec::yaw_rad).
Vec3f rotate_instance(const InstanceData& inst, const Vec3f& v);
Vec3f instance_point(const InstanceData& inst, const Vec3f& local);
Vec3f instance_normal(const InstanceData& inst, const Vec3f& local);

inline constexpr uint32_t kMaxLods = 3;

struct PrototypeLod {
    uint32_t first_index = 0;
    uint32_t index_count = 0;
};

// Geometry shared by many instances. Every LOD indexes the same vertex array.
struct ScenePrototype {
    std::string name;
    std::vector<Vertex3D> verts;
    std::vector<uint32_t> inds;
    std::vector<PrototypeLod> lods;
    Vec3f center{};        // bounding sphere, local space
    float radius = 1.0f;
    float height = 1.0f;
    uint32_t first_instance = 0;
    uint32_t instance_count = 0;
};

// Everything the backends need, independent of the camera and of the lighting mood.
struct SceneMesh {
    std::vector<Vertex3D> verts;
    std::vector<uint32_t> inds;
    std::vector<ScenePrototype> prototypes;
    std::vector<InstanceData> instances; // grouped by prototype
    Bounds3f bounds;
    uint64_t content_hash = 0;

    bool empty() const { return (verts.empty() || inds.empty()) && instances.empty(); }
    std::size_t byte_size() const;
};

struct SceneBuildOptions {
    uint32_t terrain_stride = 1;
    float section_height_m = 0.0f; // 0 = whole scene
};

// Built once per scene content and kept while the camera moves.
std::shared_ptr<const SceneMesh> acquire_scene_mesh(const GeometryContainer& geo,
                                                    const graph::EvalContext& ctx,
                                                    const SceneBuildOptions& options,
                                                    bool* cache_hit = nullptr);
void clear_scene_mesh_cache();

// scene_instances.cpp
void build_scene_instances(const GeometryContainer& geo, SceneMesh& scene);
void append_mesh_lods(ScenePrototype& proto);
void build_tree_prototype_mesh(std::vector<Vertex3D>& verts, std::vector<uint32_t>& inds);

// scene_buildings.cpp
// Outlines are in the building frame, counter-clockwise; heights count from the ground floor.
void append_outline_walls(SceneMesh& scene, const BuildingSpec& building, const std::vector<Vec3f>& outline, float y0,
                          float y1, const Vec3f& color, float mat);
void append_outline_cap(SceneMesh& scene, const BuildingSpec& building, const std::vector<Vec3f>& outline, float y,
                        const Vec3f& color, float mat);
void append_building_shell(SceneMesh& scene, const BuildingSpec& building);
// True when the mesh of the scene already holds every building of the city.
bool mesh_shows_buildings(const GeometryContainer& geo);

// scene_section.cpp
// Walls, slabs, stairs, doors and furniture of the storeys below world height `section_y`.
void append_building_interior(SceneMesh& scene, const BuildingSpec& building, float section_y);
// Removes everything above world height `section_y`.
void clip_scene_above(SceneMesh& scene, float section_y);

// scene_glb.cpp
bool write_scene_glb(const SceneMesh& scene, const std::string& path, std::size_t* out_vertices,
                     std::size_t* out_triangles, std::string* out_error);

// Primitives shared by the scene builders (renderer_3d.cpp).
// Box with facade UVs in metres (u = along the wall, v = above the base).
void append_arch_box(std::vector<Vertex3D>& verts, std::vector<uint32_t>& inds, const Vec3f& center, float yaw_rad,
                     float sx, float sy, float sz, const Vec3f& col, float wall_mat_id, float roof_mat_id,
                     float v_base_offset = 0.0f);
void append_foliage_cluster(std::vector<Vertex3D>& verts, std::vector<uint32_t>& inds, const Vec3f& center, float rx,
                            float ry, float rz, const Vec3f& col, float mat_id = 7.0f);

// native_renderer.cpp. Exactly one of `out_rgba8` and `out_image` is used.
Render3DStats render_scene_native(const std::shared_ptr<const SceneMesh>& scene, const graph::EvalContext& ctx,
                                  const Camera3D& cam, const Render3DOptions& opts, std::vector<uint8_t>* out_rgba8,
                                  VkImage out_image);

// cyveyl_backend.cpp
bool cyveyl_compiled_in();
void shutdown_cyveyl_runtime();
// Puts the running Cyveyl device, if any, in the state a driver reset leaves it in.
void lose_cyveyl_device_for_testing();
Render3DStats render_scene_cyveyl_rgba8(const SceneMesh& scene, const Camera3D& cam, const Render3DOptions& opts,
                                        std::vector<uint8_t>& out_rgba8);

} // namespace sx::viewport::detail
