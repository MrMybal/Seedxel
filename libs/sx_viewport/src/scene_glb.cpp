#include "viewport_internal.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace sx::viewport::detail {

namespace {

// Instances are plain nodes that share a mesh: every importer reads them, whereas instancing extensions are often
// ignored. Some importers expand them, so the level of detail is chosen to keep large forests loadable.
constexpr std::size_t kInstanceTriangleBudget = 3'000'000;
constexpr std::size_t kMaxTints = 4; // per prototype

Vec3f to_linear(const Vec3f& c) {
    const auto f = [](float v) { return std::pow(std::clamp(v, 0.0f, 1.0f), 2.2f); };
    return {f(c.x), f(c.y), f(c.z)};
}

struct MaterialPreset {
    const char* name;
    float metallic, roughness;
    float emissive[3];
    const char* texture;
};

constexpr MaterialPreset kPresets[] = {
    {"Terrain",             0.00f, 0.88f, {0, 0, 0}, nullptr},
    {"AsphaltRoad",         0.00f, 0.72f, {0, 0, 0}, "asphalt"},
    {"ConcretePlaza",       0.00f, 0.84f, {0, 0, 0}, "concrete"},
    {"MasonryFacade",       0.00f, 0.76f, {0, 0, 0}, "masonry"},
    {"GlassSkyscraper",     0.25f, 0.12f, {0, 0, 0}, "glass"},
    {"ArchitecturalRoof",   0.15f, 0.72f, {0, 0, 0}, "roof"},
    {"ReflectiveWater",     0.05f, 0.08f, {0, 0, 0}, nullptr},
    {"Foliage",             0.00f, 0.84f, {0, 0, 0}, nullptr},
    {"SdfCliffRock",        0.00f, 0.88f, {0, 0, 0}, nullptr},
    {"EmissiveStreetlamps", 0.00f, 0.20f, {1.0f, 0.82f, 0.48f}, nullptr},
    {"IntersectionAsphalt", 0.00f, 0.70f, {0, 0, 0}, nullptr},
    {"VehicleClearcoat",    0.55f, 0.22f, {0, 0, 0}, nullptr},
    {"NeonSignage",         0.00f, 0.25f, {0.95f, 0.75f, 0.45f}, nullptr},
    {"Interior",            0.00f, 0.80f, {0, 0, 0}, nullptr},
    {"Object",              0.00f, 0.62f, {0, 0, 0}, nullptr},
};
constexpr int kMaterialCount = static_cast<int>(std::size(kPresets));

int material_of(const Vertex3D& v) {
    return std::clamp(static_cast<int>(std::lround(v.mat_id)), 0, kMaterialCount - 1);
}

template <class Geometry>
void push_vertex(Geometry& g, const Vertex3D& v) {
    g.positions.push_back({v.px, v.py, v.pz});
    g.normals.push_back({v.nx, v.ny, v.nz});
    g.uvs.push_back({v.u, v.v});
    g.colors.push_back(to_linear({v.r, v.g, v.b}));
}

// Same order as instance_point: lean about local X, then local Z, then the yaw, local +X -> (cos, 0, sin).
io::GlbPlacedMesh::Place place_of(const InstanceData& d) {
    const float sx = std::sin(d.tilt_x * 0.5f), cx = std::cos(d.tilt_x * 0.5f);
    const float sz = std::sin(d.tilt_z * 0.5f), cz = std::cos(d.tilt_z * 0.5f);
    const float sy = std::sin(-d.yaw * 0.5f), cy = std::cos(-d.yaw * 0.5f);
    const float x = cz * sx, y = sz * sx, z = sz * cx, w = cz * cx; // about_z * about_x
    io::GlbPlacedMesh::Place place;
    place.position = {d.px, d.py, d.pz};
    place.scale = {d.sx, d.sy, d.sz};
    place.rotation[0] = cy * x + sy * z;
    place.rotation[1] = cy * y + sy * w;
    place.rotation[2] = cy * z - sy * x;
    place.rotation[3] = cy * w - sy * y;
    return place;
}

// Groups the instances of a prototype by brightness; each group gets its mean tint.
std::vector<io::GlbPlacedMesh::Tint> tints_of(const InstanceData* instances, std::size_t count) {
    std::vector<uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0u);
    const auto key = [&](uint32_t i) { return instances[i].r + instances[i].g + instances[i].b; };
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return key(a) < key(b); });
    const float low = key(order.front()), range = key(order.back()) - low;
    std::vector<io::GlbPlacedMesh::Tint> tints(range > 0.02f ? kMaxTints : 1u);
    std::vector<Vec3f> sum(tints.size());
    for (uint32_t i : order) {
        const auto t = std::min(tints.size() - 1u, static_cast<std::size_t>(range > 0.0f ? (key(i) - low) / range * static_cast<float>(tints.size()) : 0.0f));
        sum[t] = sum[t] + Vec3f{instances[i].r, instances[i].g, instances[i].b};
        tints[t].places.push_back(place_of(instances[i]));
    }
    std::vector<io::GlbPlacedMesh::Tint> filled;
    for (std::size_t t = 0; t < tints.size(); ++t) {
        if (tints[t].places.empty()) continue;
        const Vec3f mean = sum[t] * (1.0f / static_cast<float>(tints[t].places.size()));
        // The tint multiplies the sRGB-like colour; its power multiplies the linear one. It may exceed 1.
        tints[t].color = {std::pow(std::max(0.0f, mean.x), 2.2f), std::pow(std::max(0.0f, mean.y), 2.2f), std::pow(std::max(0.0f, mean.z), 2.2f)};
        filled.push_back(std::move(tints[t]));
    }
    return filled;
}

} // namespace

bool write_scene_glb(const SceneMesh& scene, const std::string& path, std::size_t* out_vertices,
                     std::size_t* out_triangles, std::string* out_error) {
    if (scene.empty()) {
        if (out_error) *out_error = "Scene contains no exportable 3D geometry";
        return false;
    }
    std::vector<io::GlbMaterialGroup> groups(kMaterialCount);
    for (int m = 0; m < kMaterialCount; ++m) {
        groups[m].name = kPresets[m].name;
        groups[m].metallic = kPresets[m].metallic;
        groups[m].roughness = kPresets[m].roughness;
        std::copy(std::begin(kPresets[m].emissive), std::end(kPresets[m].emissive), std::begin(groups[m].emissive));
    }

    {
        std::vector<uint32_t> remap(scene.verts.size(), UINT32_MAX);
        std::vector<uint8_t> group_of(scene.verts.size(), 0u);
        for (std::size_t t = 0; t + 2 < scene.inds.size(); t += 3) {
            const int m = material_of(scene.verts[scene.inds[t]]);
            auto& g = groups[m];
            for (int k = 0; k < 3; ++k) {
                const uint32_t i = scene.inds[t + k];
                // A vertex shared by two materials is written once in each group.
                if (remap[i] == UINT32_MAX || group_of[i] != m) {
                    const auto& v = scene.verts[i];
                    remap[i] = static_cast<uint32_t>(g.positions.size());
                    group_of[i] = static_cast<uint8_t>(m);
                    push_vertex(g, v);
                }
                g.indices.push_back(remap[i]);
            }
        }
    }

    std::size_t lod = 0;
    for (; lod + 1 < kMaxLods; ++lod) {
        std::size_t triangles = 0;
        for (const auto& proto : scene.prototypes) {
            const auto& range = proto.lods[std::min(lod, proto.lods.size() - 1u)];
            triangles += static_cast<std::size_t>(proto.instance_count) * (range.index_count / 3u);
        }
        if (triangles <= kInstanceTriangleBudget) break;
    }
    std::vector<io::GlbPlacedMesh> placed;
    std::vector<uint8_t> material_used(kMaterialCount, 0u);
    std::size_t vertices = 0, triangles = 0;
    for (const auto& proto : scene.prototypes) {
        if (proto.instance_count == 0) continue;
        const auto& range = proto.lods[std::min(lod, proto.lods.size() - 1u)];
        std::vector<io::GlbPlacedMesh::Part> parts(kMaterialCount);
        std::vector<uint32_t> remap(proto.verts.size(), UINT32_MAX);
        std::vector<uint8_t> group_of(proto.verts.size(), 0u);
        for (uint32_t t = 0; t + 2 < range.index_count; t += 3) {
            const uint32_t* tri = proto.inds.data() + range.first_index + t;
            const int m = material_of(proto.verts[tri[0]]);
            auto& part = parts[m];
            part.material = static_cast<std::size_t>(m);
            for (int k = 0; k < 3; ++k) {
                if (remap[tri[k]] == UINT32_MAX || group_of[tri[k]] != m) {
                    remap[tri[k]] = static_cast<uint32_t>(part.positions.size());
                    group_of[tri[k]] = static_cast<uint8_t>(m);
                    push_vertex(part, proto.verts[tri[k]]);
                }
                part.indices.push_back(remap[tri[k]]);
            }
        }
        std::erase_if(parts, [](const auto& part) { return part.indices.empty(); });
        if (parts.empty()) continue;
        for (const auto& part : parts) {
            material_used[part.material] = 1u;
            vertices += part.positions.size() * proto.instance_count;
            triangles += part.indices.size() / 3u * proto.instance_count;
        }
        placed.push_back({proto.name, std::move(parts), tints_of(scene.instances.data() + proto.first_instance, proto.instance_count)});
    }

    for (int m = 0; m < kMaterialCount; ++m) {
        auto& g = groups[m];
        if (g.indices.empty() && !material_used[m]) continue;
        vertices += g.positions.size();
        triangles += g.indices.size() / 3u;
        if (kPresets[m].texture) {
            io::synthesize_procedural_pbr_pngs(kPresets[m].texture, 128u, g.albedo_png, g.normal_png);
        }
    }
    if (out_vertices) *out_vertices = vertices;
    if (out_triangles) *out_triangles = triangles;
    return io::write_multi_material_glb(path, groups, placed, out_error);
}

} // namespace sx::viewport::detail
