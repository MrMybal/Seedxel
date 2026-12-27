#include "mesh_util.hpp"

#include "sx/core/file.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/parallel.hpp"
#include "sx/core/tree_mesh.hpp"
#include "sx/io/exchange.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>

namespace sx::io {

using namespace detail;

namespace {

constexpr uint32_t kGlbMagic = 0x46546C67u;       // "glTF"
constexpr uint32_t kGlbVersion = 2u;
constexpr uint32_t kChunkJson = 0x4E4F534Au;      // "JSON"
constexpr uint32_t kChunkBin = 0x004E4942u;       // "BIN\0"

constexpr int kByte = 5120, kUbyte = 5121, kShort = 5122, kUshort = 5123, kUint = 5125, kFloat = 5126;
constexpr int kArrayBuffer = 34962, kElementBuffer = 34963;

uint64_t pad4(uint64_t n) {
    return (n + 3u) & ~uint64_t{3u};
}

// Collects the binary blocks of a GLB by reference and streams them to disk after the JSON chunk, so an export needs
// no second copy of the geometry. Every block must stay alive until write().
class GlbBuilder {
public:
    int add_view(const void* data, std::size_t bytes, int target) {
        nlohmann::json view{{"buffer", 0}, {"byteOffset", bin_size_}, {"byteLength", bytes}};
        if (target != 0) view["target"] = target;
        views_.push_back(std::move(view));
        blocks_.push_back({data, bytes});
        bin_size_ += pad4(bytes);
        return static_cast<int>(views_.size()) - 1;
    }

    int add_accessor(const void* data, std::size_t bytes, std::size_t count, int component, const char* type, int target) {
        accessors_.push_back({{"bufferView", add_view(data, bytes, target)}, {"componentType", component}, {"count", count}, {"type", type}});
        return static_cast<int>(accessors_.size()) - 1;
    }

    int add_vectors(const std::vector<Vec3f>& values) {
        return add_accessor(values.data(), values.size() * sizeof(Vec3f), values.size(), kFloat, "VEC3", kArrayBuffer);
    }
    int add_vectors(const std::vector<Vec2f>& values) {
        return add_accessor(values.data(), values.size() * sizeof(Vec2f), values.size(), kFloat, "VEC2", kArrayBuffer);
    }

    // Primitive without its material. Optional attributes are skipped when absent or of the wrong length.
    nlohmann::json add_primitive(const std::vector<Vec3f>& positions,
                                 const std::vector<uint32_t>& indices,
                                 const std::vector<Vec3f>* normals,
                                 const std::vector<Vec2f>* uvs,
                                 const std::vector<Vec3f>* colors) {
        Bounds3f b;
        for (const Vec3f& p : positions) b.expand(p);
        nlohmann::json attributes = nlohmann::json::object();
        const int position = add_vectors(positions);
        accessors_[static_cast<std::size_t>(position)]["min"] = {b.min_pt.x, b.min_pt.y, b.min_pt.z};
        accessors_[static_cast<std::size_t>(position)]["max"] = {b.max_pt.x, b.max_pt.y, b.max_pt.z};
        attributes["POSITION"] = position;
        if (normals && normals->size() == positions.size()) attributes["NORMAL"] = add_vectors(*normals);
        if (uvs && uvs->size() == positions.size()) attributes["TEXCOORD_0"] = add_vectors(*uvs);
        if (colors && colors->size() == positions.size()) attributes["COLOR_0"] = add_vectors(*colors);
        const int index = add_accessor(indices.data(), indices.size() * sizeof(uint32_t), indices.size(), kUint, "SCALAR", kElementBuffer);
        return {{"attributes", std::move(attributes)}, {"indices", index}};
    }

    // `nodes`, when given, is the ready-made JSON text of the node array: with one node per instance, building it as
    // a document would take many times its size in memory.
    bool write(const std::string& path, nlohmann::json gltf, std::string_view nodes, std::string* error_out) {
        gltf["buffers"] = nlohmann::json::array({{{"byteLength", bin_size_}}});
        gltf["bufferViews"] = std::move(views_);
        gltf["accessors"] = std::move(accessors_);
        std::string text = gltf.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        if (!nodes.empty()) {
            text.pop_back(); // Closing brace of the document
            text.append(",\"nodes\":").append(nodes).push_back('}');
        }
        text.resize(static_cast<std::size_t>(pad4(text.size())), ' ');
        if (!check_glb_size(text.size(), bin_size_, error_out)) return false;

        AtomicFile file;
        if (!file.open(path, error_out)) return false;
        const uint32_t header[5] = {kGlbMagic, kGlbVersion, static_cast<uint32_t>(28u + text.size() + bin_size_),
                                    static_cast<uint32_t>(text.size()), kChunkJson};
        const uint32_t bin_header[2] = {static_cast<uint32_t>(bin_size_), kChunkBin};
        file.write(header, sizeof(header));
        file.write(text);
        file.write(bin_header, sizeof(bin_header));
        for (const Block& block : blocks_) {
            static constexpr char kZero[4]{};
            file.write(block.data, block.bytes);
            file.write(kZero, static_cast<std::size_t>(pad4(block.bytes) - block.bytes));
        }
        return file.commit(error_out);
    }

private:
    struct Block {
        const void* data;
        std::size_t bytes;
    };
    nlohmann::json views_ = nlohmann::json::array();
    nlohmann::json accessors_ = nlohmann::json::array();
    std::vector<Block> blocks_;
    uint64_t bin_size_ = 0;
};

void append(std::string& out, std::string_view text) { out.append(text); }
void append(std::string& out, float v) {
    char text[32];
    const auto r = std::to_chars(text, text + sizeof(text), v);
    out.append(text, r.ptr);
}
template <class... Args>
void append_all(std::string& out, const Args&... args) {
    (append(out, args), ...);
}

// One node per instance is written as text: `mesh_ref` is `{"mesh":N,"translation":[`.
void append_node(std::string& nodes, const std::string& mesh_ref, const Vec3f& t, const float (&q)[4], const Vec3f& s) {
    append_all(nodes, ",", mesh_ref, t.x, ",", t.y, ",", t.z, "],\"rotation\":[", q[0], ",", q[1], ",", q[2], ",", q[3],
               "],\"scale\":[", s.x, ",", s.y, ",", s.z, "]}");
}
std::string node_mesh_ref(std::size_t mesh) {
    return "{\"mesh\":" + std::to_string(mesh) + ",\"translation\":[";
}

nlohmann::json single_scene(const char* generator) {
    return {{"asset", {{"version", "2.0"}, {"generator", generator}}},
            {"scene", 0},
            {"scenes", nlohmann::json::array({{{"nodes", {0}}}})}};
}

nlohmann::json plain_material(const std::string& name, bool vertex_colors) {
    // COLOR_0 multiplies the base color, which must then be white.
    const double tint = vertex_colors ? 1.0 : 0.75;
    return {{"name", name},
            {"pbrMetallicRoughness", {{"baseColorFactor", {tint, tint, tint, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.85}}}};
}

bool has_colors(const PolyMesh& mesh) {
    return mesh.colors && mesh.colors->size() == mesh.vertex_count();
}

nlohmann::json add_mesh(GlbBuilder& glb, nlohmann::json& materials, const PolyMesh& mesh, const std::string& fallback_material) {
    auto primitive = glb.add_primitive(*mesh.positions, *mesh.indices, mesh.normals.get(), mesh.uvs.get(), mesh.colors.get());
    primitive["material"] = materials.size();
    materials.push_back(plain_material(mesh.material_name.empty() ? fallback_material : mesh.material_name, has_colors(mesh)));
    return {{"primitives", nlohmann::json::array({std::move(primitive)})}};
}

} // namespace

std::shared_ptr<PolyMesh> heightfield_to_polymesh(const Heightfield& hf,
                                                  const std::vector<float>& heights,
                                                  uint32_t stride) {
    auto mesh = std::make_shared<PolyMesh>();
    mesh->material_name = "SeedxelTerrain";
    mesh->residency = BufferResidency::CpuOnly;
    if (hf.width == 0 || hf.height == 0 || heights.size() < static_cast<std::size_t>(hf.width) * hf.height) {
        mesh->positions = std::make_shared<std::vector<Vec3f>>();
        mesh->indices = std::make_shared<std::vector<uint32_t>>();
        return mesh;
    }

    // Every `stride`-th sample, and always the last one so that the mesh covers the whole field.
    stride = std::max(1u, stride);
    auto sampled = [stride](uint32_t count) {
        std::vector<uint32_t> at;
        for (uint64_t i = 0; i < count; i += stride) at.push_back(static_cast<uint32_t>(i));
        if (at.back() != count - 1u) at.push_back(count - 1u);
        return at;
    };
    const std::vector<uint32_t> xs = sampled(hf.width), ys = sampled(hf.height);
    const std::size_t gw = xs.size(), gh = ys.size();

    auto positions = std::make_shared<std::vector<Vec3f>>(gw * gh);
    auto normals = std::make_shared<std::vector<Vec3f>>(gw * gh);
    auto uvs = std::make_shared<std::vector<Vec2f>>(gw * gh);
    auto indices = std::make_shared<std::vector<uint32_t>>((gw - 1) * (gh - 1) * 6);

    const float cell_x = std::max(1e-4f, hf.cell_size_x());
    const float cell_z = std::max(1e-4f, hf.cell_size_z());
    auto height_at = [&](uint32_t x, uint32_t y) { return heights[static_cast<std::size_t>(y) * hf.width + x]; };
    // Central difference, one-sided at the borders.
    auto slope = [](float before, float after, uint32_t cells, float cell) {
        return cells == 0 ? 0.0f : (after - before) / (static_cast<float>(cells) * cell);
    };
    const std::size_t rows_per_chunk = std::max<std::size_t>(1, 65536 / gw);
    parallel_for(0, gh, rows_per_chunk, [&](std::size_t begin, std::size_t end) {
        for (std::size_t gy = begin; gy < end; ++gy) {
            const uint32_t y = ys[gy], y0 = y > 0 ? y - 1 : y, y1 = std::min(y + 1, hf.height - 1);
            const float v = static_cast<float>(y) / std::max(1.0f, static_cast<float>(hf.height - 1u));
            for (std::size_t gx = 0; gx < gw; ++gx) {
                const uint32_t x = xs[gx], x0 = x > 0 ? x - 1 : x, x1 = std::min(x + 1, hf.width - 1);
                const float u = static_cast<float>(x) / std::max(1.0f, static_cast<float>(hf.width - 1u));
                const std::size_t vi = gy * gw + gx;
                (*positions)[vi] = {u * hf.world_size_x, height_at(x, y), v * hf.world_size_z};
                (*uvs)[vi] = {u, v};
                const float dx = slope(height_at(x0, y), height_at(x1, y), x1 - x0, cell_x);
                const float dz = slope(height_at(x, y0), height_at(x, y1), y1 - y0, cell_z);
                (*normals)[vi] = normalize({-dx, 1.0f, -dz});
            }
            if (gy + 1 == gh) continue;
            uint32_t* out = indices->data() + gy * (gw - 1) * 6;
            for (std::size_t gx = 0; gx + 1 < gw; ++gx, out += 6) {
                const uint32_t i00 = static_cast<uint32_t>(gy * gw + gx), i10 = i00 + 1u;
                const uint32_t i01 = i00 + static_cast<uint32_t>(gw), i11 = i01 + 1u;
                // Counter-clockwise winding facing +Y
                out[0] = i00; out[1] = i01; out[2] = i10;
                out[3] = i10; out[4] = i01; out[5] = i11;
            }
        }
    });

    mesh->positions = std::move(positions);
    mesh->normals = std::move(normals);
    mesh->uvs = std::move(uvs);
    mesh->indices = std::move(indices);
    return mesh;
}

bool check_glb_size(uint64_t json_bytes, uint64_t binary_bytes, std::string* error_out) {
    constexpr uint64_t kLimit = std::numeric_limits<uint32_t>::max();
    if (json_bytes <= kLimit && binary_bytes <= kLimit && 28u + json_bytes + binary_bytes <= kLimit) return true;
    if (error_out)
        *error_out = "The scene needs " + std::to_string((json_bytes + binary_bytes) >> 20) +
                     " MiB but a GLB file cannot exceed 4 GiB: increase the stride or export it in several files";
    return false;
}

bool write_mesh_glb(const std::string& path,
                    const PolyMesh& mesh,
                    std::string* error_out) {
    if (!check_mesh(mesh, "GLB", error_out)) return false;
    GlbBuilder glb;
    auto gltf = single_scene("Seedxel " SEEDXEL_VERSION);
    auto materials = nlohmann::json::array();
    gltf["meshes"] = nlohmann::json::array({add_mesh(glb, materials, mesh, "SeedxelMaterial")});
    gltf["materials"] = std::move(materials);
    gltf["nodes"] = nlohmann::json::array({{{"mesh", 0}, {"name", mesh.material_name.empty() ? "SeedxelMesh" : mesh.material_name}}});
    return glb.write(path, std::move(gltf), {}, error_out);
}

bool write_multi_material_glb(const std::string& path,
                              const std::vector<GlbMaterialGroup>& groups,
                              std::string* error_out) {
    return write_multi_material_glb(path, groups, {}, error_out);
}

bool write_multi_material_glb(const std::string& path,
                              const std::vector<GlbMaterialGroup>& groups,
                              const std::vector<GlbPlacedMesh>& placed,
                              std::string* error_out) {
    std::vector<uint8_t> used(groups.size(), 0u);
    for (const auto& mesh : placed) {
        for (const auto& part : mesh.parts) {
            if (part.material >= groups.size() || part.positions.empty() || part.indices.empty() || part.indices.size() % 3 != 0 ||
                part.normals.size() != part.positions.size() || part.uvs.size() != part.positions.size() ||
                part.colors.size() != part.positions.size() ||
                *std::max_element(part.indices.begin(), part.indices.end()) >= part.positions.size()) {
                if (error_out) *error_out = "Cannot write GLB: mesh '" + mesh.name + "' has invalid geometry";
                return false;
            }
            used[part.material] = 1u;
        }
    }
    std::vector<std::size_t> material_index(groups.size(), 0u);
    GlbBuilder glb;
    nlohmann::json materials = nlohmann::json::array();
    nlohmann::json primitives = nlohmann::json::array();
    nlohmann::json images = nlohmann::json::array();
    nlohmann::json textures = nlohmann::json::array();

    auto embed_png_texture = [&](const std::vector<uint8_t>& png_bytes) -> int {
        images.push_back({{"bufferView", glb.add_view(png_bytes.data(), png_bytes.size(), 0)}, {"mimeType", "image/png"}});
        textures.push_back({{"sampler", 0}, {"source", images.size() - 1}});
        return static_cast<int>(textures.size()) - 1;
    };

    for (std::size_t group = 0; group < groups.size(); ++group) {
        const auto& g = groups[group];
        const bool has_geometry = !g.positions.empty() && !g.indices.empty();
        if (!has_geometry && !used[group]) continue;
        if (has_geometry && (g.indices.size() % 3 != 0 ||
            *std::max_element(g.indices.begin(), g.indices.end()) >= g.positions.size())) {
            if (error_out) *error_out = "Cannot write GLB: material group '" + g.name + "' has invalid indices";
            return false;
        }

        nlohmann::json pbr = {
            {"baseColorFactor", {g.base_color[0], g.base_color[1], g.base_color[2], g.base_color[3]}},
            {"metallicFactor", g.metallic},
            {"roughnessFactor", g.roughness},
        };
        if (!g.albedo_png.empty()) pbr["baseColorTexture"] = {{"index", embed_png_texture(g.albedo_png)}};
        nlohmann::json mat = {
            {"name", g.name.empty() ? "SeedxelMat" : g.name},
            {"pbrMetallicRoughness", std::move(pbr)},
            {"doubleSided", true},
        };
        if (!g.normal_png.empty()) mat["normalTexture"] = {{"index", embed_png_texture(g.normal_png)}, {"scale", 1.0}};
        if (g.emissive[0] > 0.0f || g.emissive[1] > 0.0f || g.emissive[2] > 0.0f) {
            mat["emissiveFactor"] = {g.emissive[0], g.emissive[1], g.emissive[2]};
        }
        material_index[group] = materials.size();
        materials.push_back(std::move(mat));
        if (!has_geometry) continue;
        auto primitive = glb.add_primitive(g.positions, g.indices, &g.normals, &g.uvs, &g.colors);
        primitive["material"] = material_index[group];
        primitives.push_back(std::move(primitive));
    }

    nlohmann::json meshes = nlohmann::json::array(), parents = nlohmann::json::array();
    if (!primitives.empty()) {
        meshes.push_back({{"name", "SeedxelAAAScene"}, {"primitives", std::move(primitives)}});
        parents.push_back({{"mesh", 0}, {"name", "SeedxelAAAScene"}});
    }
    std::size_t next = parents.size(); // First node after the parents
    for (const auto& mesh : placed) {
        if (std::any_of(mesh.tints.begin(), mesh.tints.end(), [](const auto& t) { return !t.places.empty(); })) ++next;
    }
    std::string nodes;
    std::deque<std::vector<Vec3f>> tinted; // Alive until the file is written
    for (const auto& mesh : placed) {
        std::vector<nlohmann::json> shared;
        std::vector<std::size_t> children;
        for (const auto& tint : mesh.tints) {
            if (tint.places.empty()) continue;
            nlohmann::json list = nlohmann::json::array();
            for (std::size_t p = 0; p < mesh.parts.size(); ++p) {
                const auto& part = mesh.parts[p];
                if (p >= shared.size()) {
                    shared.push_back(glb.add_primitive(part.positions, part.indices, &part.normals, &part.uvs, nullptr));
                    shared.back()["material"] = material_index[part.material];
                }
                auto& colors = tinted.emplace_back(part.colors);
                for (Vec3f& c : colors) {
                    c = {std::min(1.0f, c.x * tint.color.x), std::min(1.0f, c.y * tint.color.y), std::min(1.0f, c.z * tint.color.z)};
                }
                auto primitive = shared[p];
                primitive["attributes"]["COLOR_0"] = glb.add_vectors(colors);
                list.push_back(std::move(primitive));
            }
            const std::string mesh_ref = node_mesh_ref(meshes.size());
            meshes.push_back({{"name", mesh.name}, {"primitives", std::move(list)}});
            for (const auto& place : tint.places) {
                append_node(nodes, mesh_ref, place.position, place.rotation, place.scale);
                children.push_back(next++);
            }
        }
        if (!children.empty()) parents.push_back({{"name", mesh.name}, {"children", std::move(children)}});
    }
    if (parents.empty()) {
        if (error_out) *error_out = "Cannot export empty multi-material GLB";
        return false;
    }

    auto gltf = single_scene("Seedxel Multi-Material PBR GLB Exporter");
    std::vector<std::size_t> roots(parents.size());
    for (std::size_t i = 0; i < roots.size(); ++i) roots[i] = i;
    gltf["scenes"][0]["nodes"] = std::move(roots);
    gltf["materials"] = std::move(materials);
    gltf["meshes"] = std::move(meshes);
    if (!images.empty()) {
        gltf["images"] = std::move(images);
        gltf["textures"] = std::move(textures);
        gltf["samplers"] = nlohmann::json::array({{
            {"magFilter", 9729},
            {"minFilter", 9987},
            {"wrapS", 10497},
            {"wrapT", 10497},
        }});
    }
    std::string node_text = parents.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    node_text.pop_back();
    node_text.append(nodes).push_back(']');
    return glb.write(path, std::move(gltf), node_text, error_out);
}

// ============================================================================
// Instances
// ============================================================================
namespace {

// Double-sided crossed quads, 1 m high, for grass and other small plants.
std::shared_ptr<const PolyMesh> make_tuft() {
    CornerMesh m;
    for (int k = 0; k < 3; ++k) {
        const float a = static_cast<float>(k) * 1.0471976f, x = std::cos(a) * 0.5f, z = std::sin(a) * 0.5f;
        const auto base = static_cast<uint32_t>(m.positions.size());
        m.positions.insert(m.positions.end(), {{-x, 0.0f, -z}, {x, 0.0f, z}, {x * 0.4f, 1.0f, z * 0.4f}, {-x * 0.4f, 1.0f, -z * 0.4f}});
        for (const uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u, 0u, 2u, 1u, 0u, 3u, 2u}) m.position_index.push_back(base + i);
    }
    m.colors.assign(m.positions.size(), {0.14f, 0.34f, 0.10f});
    m.color_index = m.position_index;
    auto mesh = std::make_shared<PolyMesh>(weld(std::move(m)));
    mesh->material_name = "GrassTuft";
    return mesh;
}

// Low-poly boulder of radius 0.5 m resting on the ground.
std::shared_ptr<const PolyMesh> make_rock() {
    CornerMesh m;
    m.positions = {{0.0f, 0.62f, 0.05f}, {0.48f, 0.24f, 0.08f}, {0.12f, 0.28f, 0.46f}, {-0.44f, 0.22f, 0.20f},
                   {-0.30f, 0.26f, -0.38f}, {0.26f, 0.20f, -0.42f}, {0.0f, -0.08f, 0.0f}};
    for (uint32_t k = 0; k < 5; ++k) {
        const uint32_t a = 1 + k, b = 1 + (k + 1) % 5;
        for (const uint32_t i : {0u, b, a, 6u, a, b}) m.position_index.push_back(i);
    }
    m.colors.assign(m.positions.size(), {0.30f, 0.28f, 0.26f});
    m.color_index = m.position_index;
    auto mesh = std::make_shared<PolyMesh>(weld(std::move(m)));
    mesh->material_name = "Rock";
    return mesh;
}

// Box of half-width `radius` standing on the ground, for props without geometry.
std::shared_ptr<const PolyMesh> make_box(float radius) {
    const float r = std::max(0.05f, radius);
    CornerMesh m;
    for (int i = 0; i < 8; ++i) m.positions.push_back({i & 1 ? r : -r, i & 2 ? 2.0f * r : 0.0f, i & 4 ? r : -r});
    m.position_index = {0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5};
    auto mesh = std::make_shared<PolyMesh>(weld(std::move(m)));
    mesh->material_name = "Prop";
    return mesh;
}

struct Quat {
    double x = 0.0, y = 0.0, z = 0.0, w = 1.0;
    Quat operator*(const Quat& o) const {
        return {w * o.x + x * o.w + y * o.z - z * o.y, w * o.y - x * o.z + y * o.w + z * o.x,
                w * o.z + x * o.y - y * o.x + z * o.w, w * o.w - x * o.x - y * o.y - z * o.z};
    }
};

// Lean about local X then local Z, then the yaw shared by all city and instance data: local +X -> (cos, 0, sin).
Quat instance_rotation(const InstanceSet& set, std::size_t i) {
    const Vec3f tilt = set.tilt_at(i);
    const double yaw = i < set.yaw_radians.size() ? set.yaw_radians[i] : 0.0;
    const Quat about_x{std::sin(tilt.x * 0.5), 0.0, 0.0, std::cos(tilt.x * 0.5)};
    const Quat about_z{0.0, 0.0, std::sin(tilt.z * 0.5), std::cos(tilt.z * 0.5)};
    const Quat about_y{0.0, std::sin(-yaw * 0.5), 0.0, std::cos(-yaw * 0.5)};
    return about_y * (about_z * about_x);
}

} // namespace

std::shared_ptr<const PolyMesh> instance_prototype_mesh(const InstancePrototype& prototype) {
    if (prototype.mesh && prototype.mesh->triangle_count() > 0) return prototype.mesh;
    if (const std::string ext = lower_extension(prototype.asset_path); ext == ".glb" || ext == ".obj" || ext == ".fbx") {
        auto asset = std::make_shared<PolyMesh>();
        if (read_mesh_universal(prototype.asset_path, *asset)) return asset;
    }
    const std::string kind = prototype.category + " " + prototype.name;
    auto is = [&](const char* word) { return kind.find(word) != std::string::npos; };
    if (is("rock") || is("stone") || is("boulder")) return make_rock();
    if (is("grass") || is("flower") || is("fern")) return make_tuft();
    if (prototype.stratum >= 3) return make_box(prototype.footprint_radius);
    TreeMeshParams params;
    params.lod = 3;
    params.seed = prototype.id + 1;
    params.crown_radius_m = std::max(0.3f, prototype.footprint_radius);
    params.dead = is("dead") || is("fallen") || is("snag");
    params.stump = is("stump");
    if (is("shrub") || is("bush") || prototype.stratum == 1) {
        params.species = "bush";
        params.height_m = std::max(0.5f, prototype.footprint_radius * 1.2f);
    } else {
        for (const char* species : {"pine", "cypress", "birch", "oak"})
            if (is(species)) params.species = species;
        if (is("maple")) params.species = "autumn_maple";
        params.height_m = std::max(2.0f, prototype.footprint_radius * 4.0f);
    }
    return build_tree_mesh(params);
}

bool write_instanced_glb(const std::string& path,
                         const PolyMesh* mesh,
                         const InstanceSet& instances,
                         std::string* error_out) {
    const bool has_mesh = mesh && mesh->triangle_count() > 0;
    if (has_mesh && !check_mesh(*mesh, "GLB", error_out)) return false;
    if (!has_mesh && instances.empty()) {
        if (error_out) *error_out = "Cannot write GLB: there is neither a mesh nor an instance";
        return false;
    }

    // Instances grouped by prototype, in order.
    std::vector<std::vector<uint32_t>> members(instances.prototypes.size());
    for (std::size_t i = 0; i < instances.count(); ++i) {
        uint32_t id = i < instances.prototype_ids.size() ? instances.prototype_ids[i] : 0;
        if (id >= members.size()) {
            const auto by_id = std::find_if(instances.prototypes.begin(), instances.prototypes.end(),
                                            [&](const InstancePrototype& p) { return p.id == id; });
            if (by_id == instances.prototypes.end()) {
                if (error_out) *error_out = "Cannot write GLB: instance " + std::to_string(i) + " has no prototype";
                return false;
            }
            id = static_cast<uint32_t>(by_id - instances.prototypes.begin());
        }
        members[id].push_back(static_cast<uint32_t>(i));
    }

    GlbBuilder glb;
    nlohmann::json meshes = nlohmann::json::array(), materials = nlohmann::json::array();
    std::vector<std::shared_ptr<const PolyMesh>> alive; // Until the file is written
    nlohmann::json groups = nlohmann::json::array(); // One parent node per prototype
    std::string nodes;                               // Text of the instance nodes, after the parents
    std::size_t parents = has_mesh ? 1u : 0u;
    for (const auto& m : members) parents += m.empty() ? 0u : 1u;
    std::size_t next = parents;
    if (has_mesh) {
        meshes.push_back(add_mesh(glb, materials, *mesh, "SeedxelMaterial"));
        groups.push_back({{"mesh", 0}, {"name", mesh->material_name.empty() ? "SeedxelMesh" : mesh->material_name}});
    }
    for (std::size_t p = 0; p < members.size(); ++p) {
        if (members[p].empty()) continue;
        const auto& prototype = instances.prototypes[p];
        const std::string name = prototype.name.empty() ? "Prototype_" + std::to_string(p) : prototype.name;
        alive.push_back(instance_prototype_mesh(prototype));
        if (!check_mesh(*alive.back(), "GLB", error_out)) return false;
        const std::string mesh_ref = node_mesh_ref(meshes.size());
        meshes.push_back(add_mesh(glb, materials, *alive.back(), name));
        meshes.back()["name"] = name;
        std::vector<std::size_t> children(members[p].size());
        for (std::size_t k = 0; k < children.size(); ++k) children[k] = next++;
        groups.push_back({{"name", name}, {"children", std::move(children)}});
        for (const uint32_t i : members[p]) {
            const Vec3f& t = instances.positions[i];
            const Vec3f s = instances.scale3_at(i);
            const Quat q = instance_rotation(instances, i);
            const float rotation[4] = {static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z), static_cast<float>(q.w)};
            append_node(nodes, mesh_ref, t, rotation, s);
        }
    }

    auto gltf = single_scene("Seedxel " SEEDXEL_VERSION);
    std::vector<std::size_t> roots(parents);
    for (std::size_t i = 0; i < parents; ++i) roots[i] = i;
    gltf["scenes"][0]["nodes"] = std::move(roots);
    gltf["meshes"] = std::move(meshes);
    gltf["materials"] = std::move(materials);
    std::string node_text = groups.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    node_text.pop_back();
    node_text.append(nodes).push_back(']');
    return glb.write(path, std::move(gltf), node_text, error_out);
}

// ============================================================================
// Reader
// ============================================================================
namespace {

struct GlbError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Splits a GLB file into its JSON document and its binary chunk. Nothing is assumed about the sizes it declares.
nlohmann::json open_glb(const std::vector<uint8_t>& file, const uint8_t** bin, std::size_t* bin_size) {
    auto u32 = [&](std::size_t at) {
        uint32_t v = 0;
        std::memcpy(&v, file.data() + at, sizeof(v));
        return v;
    };
    if (file.size() < 20 || u32(0) != kGlbMagic) throw GlbError("not a binary glTF file (text .gltf files must be exported as .glb)");
    if (u32(4) != kGlbVersion) throw GlbError("only glTF 2.0 is supported");
    const std::size_t length = u32(8);
    if (length > file.size() || length < 20) throw GlbError("the file is truncated");
    if (u32(16) != kChunkJson || u32(12) > length - 20) throw GlbError("missing JSON chunk");
    const std::size_t json_size = u32(12);
    auto gltf = nlohmann::json::parse(file.data() + 20, file.data() + 20 + json_size, nullptr, false);
    if (!gltf.is_object()) throw GlbError("invalid glTF JSON");
    *bin = nullptr;
    *bin_size = 0;
    for (std::size_t at = 20 + json_size; at + 8 <= length;) {
        const std::size_t size = u32(at);
        if (size > length - at - 8) throw GlbError("a chunk is larger than the file");
        if (u32(at + 4) == kChunkBin) {
            *bin = file.data() + at + 8;
            *bin_size = size;
            break;
        }
        at += 8 + size;
    }
    return gltf;
}

// Column-major affine transform.
struct Affine {
    std::array<double, 16> m{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

    Affine operator*(const Affine& o) const {
        Affine r;
        for (std::size_t c = 0; c < 4; ++c)
            for (std::size_t i = 0; i < 4; ++i) {
                double s = 0.0;
                for (std::size_t k = 0; k < 4; ++k) s += m[k * 4 + i] * o.m[c * 4 + k];
                r.m[c * 4 + i] = s;
            }
        return r;
    }
    bool is_identity() const { return m == Affine{}.m; }
    Vec3f point(const Vec3f& p) const {
        auto axis = [&](std::size_t i) { return static_cast<float>(m[i] * p.x + m[4 + i] * p.y + m[8 + i] * p.z + m[12 + i]); };
        return {axis(0), axis(1), axis(2)};
    }
    double cofactor(std::size_t row, std::size_t column) const {
        const std::size_t a = (row + 1) % 3, b = (row + 2) % 3, c = (column + 1) % 3, d = (column + 2) % 3;
        return m[c * 4 + a] * m[d * 4 + b] - m[d * 4 + a] * m[c * 4 + b];
    }
    double determinant() const { return m[0] * cofactor(0, 0) + m[4] * cofactor(0, 1) + m[8] * cofactor(0, 2); }
    // Inverse transpose up to a positive factor.
    Vec3f normal(const Vec3f& n, double sign) const {
        double v[3];
        for (std::size_t i = 0; i < 3; ++i) v[i] = sign * (cofactor(i, 0) * n.x + cofactor(i, 1) * n.y + cofactor(i, 2) * n.z);
        const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (!(len > 0.0)) return {0.0f, 1.0f, 0.0f};
        return {static_cast<float>(v[0] / len), static_cast<float>(v[1] / len), static_cast<float>(v[2] / len)};
    }
};

class GlbReader {
public:
    GlbReader(const nlohmann::json& gltf, const uint8_t* bin, std::size_t bin_size) : gltf_(gltf), bin_(bin), bin_size_(bin_size) {}

    PolyMesh read() {
        for (const auto& extension : array("extensionsRequired")) {
            const auto name = extension.get<std::string>();
            if (name == "KHR_draco_mesh_compression" || name == "EXT_meshopt_compression" || name == "KHR_meshopt_compression")
                throw GlbError("the geometry is compressed with " + name + ", export it without compression");
        }
        if (array("meshes").empty()) throw GlbError("the file contains no mesh");
        const auto& nodes = array("nodes");
        const auto& scenes = array("scenes");
        visited_.assign(nodes.size(), false);
        if (!scenes.empty()) {
            const auto& scene = scenes.at(index(gltf_, "scene", 0));
            if (const auto it = scene.find("nodes"); it != scene.end()) visit(*it);
        } else if (!nodes.empty()) {
            std::vector<bool> is_child(nodes.size(), false);
            for (const auto& node : nodes) {
                if (const auto it = node.find("children"); it != node.end())
                    for (const auto& child : *it) is_child.at(as_index(child)) = true;
            }
            nlohmann::json roots = nlohmann::json::array();
            for (std::size_t i = 0; i < nodes.size(); ++i)
                if (!is_child[i]) roots.push_back(i);
            visit(roots);
        } else {
            for (std::size_t i = 0; i < array("meshes").size(); ++i) add_mesh(i, Affine{});
        }
        if (indices_->empty()) throw GlbError("the default scene contains no triangle");

        PolyMesh out;
        const std::size_t count = positions_->size();
        out.positions = positions_;
        out.indices = indices_;
        if (any_normals_) out.normals = normals_;
        if (any_uvs_) out.uvs = uvs_;
        if (any_colors_) {
            colors_->resize(count, Vec3f{1.0f, 1.0f, 1.0f});
            out.colors = colors_;
        }
        out.material_name = material_name_;
        out.residency = BufferResidency::CpuOnly;
        return out;
    }

private:
    struct Accessor {
        const uint8_t* data = nullptr;
        std::size_t count = 0;
        std::size_t stride = 0;
        int component = 0;
        std::size_t component_size = 0;
        std::size_t width = 0;
        bool normalized = false;

        float value(std::size_t i, std::size_t k) const {
            const uint8_t* at = data + i * stride + k * component_size;
            auto load = [at](auto v) {
                std::memcpy(&v, at, sizeof(v));
                return v;
            };
            switch (component) {
            case kFloat: return load(float{});
            case kUbyte: return static_cast<float>(*at) / (normalized ? 255.0f : 1.0f);
            case kUshort: return static_cast<float>(load(uint16_t{})) / (normalized ? 65535.0f : 1.0f);
            case kByte: return normalized ? std::max(static_cast<float>(load(int8_t{})) / 127.0f, -1.0f) : static_cast<float>(load(int8_t{}));
            case kShort: return normalized ? std::max(static_cast<float>(load(int16_t{})) / 32767.0f, -1.0f) : static_cast<float>(load(int16_t{}));
            default: return static_cast<float>(load(uint32_t{}));
            }
        }
        uint32_t index(std::size_t i) const {
            const uint8_t* at = data + i * stride;
            if (component == kUbyte) return *at;
            if (component == kUshort) {
                uint16_t v = 0;
                std::memcpy(&v, at, sizeof(v));
                return v;
            }
            uint32_t v = 0;
            std::memcpy(&v, at, sizeof(v));
            return v;
        }
    };

    const nlohmann::json& array(const char* name) const {
        static const nlohmann::json empty = nlohmann::json::array();
        const auto it = gltf_.find(name);
        if (it == gltf_.end()) return empty;
        if (!it->is_array()) throw GlbError(std::string(name) + " is not an array");
        return *it;
    }

    static std::size_t as_index(const nlohmann::json& j) {
        if (!j.is_number_unsigned()) throw GlbError("an index or a size is not a positive integer");
        return j.get<std::size_t>();
    }
    static std::size_t index(const nlohmann::json& object, const char* name, std::size_t fallback) {
        const auto it = object.find(name);
        return it == object.end() ? fallback : as_index(*it);
    }

    Accessor accessor(const nlohmann::json& reference, std::size_t min_width, std::size_t max_width) const {
        const auto& acc = array("accessors").at(as_index(reference));
        if (acc.contains("sparse")) throw GlbError("sparse accessors are not supported");
        Accessor a;
        a.count = as_index(acc.at("count"));
        a.component = static_cast<int>(as_index(acc.at("componentType")));
        a.normalized = acc.value("normalized", false);
        const auto type = acc.at("type").get<std::string>();
        a.width = type == "SCALAR" ? 1 : type == "VEC2" ? 2 : type == "VEC3" ? 3 : type == "VEC4" ? 4 : 0;
        if (a.width < min_width || a.width > max_width) throw GlbError("an accessor has the unexpected type " + type);
        a.component_size = a.component == kByte || a.component == kUbyte     ? 1
                         : a.component == kShort || a.component == kUshort   ? 2
                         : a.component == kUint || a.component == kFloat     ? 4
                                                                             : 0;
        if (a.component_size == 0) throw GlbError("an accessor has an unknown component type");
        if (!acc.contains("bufferView")) throw GlbError("an accessor has no data");

        const auto& view = array("bufferViews").at(as_index(acc["bufferView"]));
        const auto& buffer = array("buffers").at(index(view, "buffer", 0));
        if (index(view, "buffer", 0) != 0 || buffer.contains("uri") || !bin_)
            throw GlbError("the geometry is stored outside of the GLB binary chunk");
        const std::size_t view_offset = index(view, "byteOffset", 0), view_size = as_index(view.at("byteLength"));
        const std::size_t offset = index(acc, "byteOffset", 0), element = a.width * a.component_size;
        a.stride = index(view, "byteStride", element);
        if (view_offset > bin_size_ || view_size > bin_size_ - view_offset) throw GlbError("a buffer view exceeds the binary chunk");
        // Written so that no product or sum can overflow, whatever the file declares.
        if (a.stride < element || a.stride > 65536 || offset > view_size ||
            (a.count > 0 && (view_size - offset < element || (view_size - offset - element) / a.stride < a.count - 1)))
            throw GlbError("an accessor exceeds its buffer view");
        a.data = bin_ + view_offset + offset;
        return a;
    }

    static Affine transform(const nlohmann::json& node) {
        Affine t;
        auto read = [&](const char* name, double* out, std::size_t count) {
            const auto it = node.find(name);
            if (it == node.end()) return;
            if (!it->is_array() || it->size() != count) throw GlbError(std::string("invalid node ") + name);
            for (std::size_t i = 0; i < count; ++i) out[i] = (*it)[i].get<double>();
        };
        if (node.contains("matrix")) {
            read("matrix", t.m.data(), 16);
            return t;
        }
        double p[3] = {0, 0, 0}, q[4] = {0, 0, 0, 1}, s[3] = {1, 1, 1};
        read("translation", p, 3);
        read("rotation", q, 4);
        read("scale", s, 3);
        const double x = q[0], y = q[1], z = q[2], w = q[3];
        t.m = {(1 - 2 * (y * y + z * z)) * s[0], 2 * (x * y + z * w) * s[0], 2 * (x * z - y * w) * s[0], 0,
               2 * (x * y - z * w) * s[1], (1 - 2 * (x * x + z * z)) * s[1], 2 * (y * z + x * w) * s[1], 0,
               2 * (x * z + y * w) * s[2], 2 * (y * z - x * w) * s[2], (1 - 2 * (x * x + y * y)) * s[2], 0,
               p[0], p[1], p[2], 1};
        return t;
    }

    // Depth first, children in file order. Explicit stack: a file may nest nodes arbitrarily deep.
    void visit(const nlohmann::json& roots) {
        const auto& nodes = array("nodes");
        std::vector<std::pair<std::size_t, Affine>> stack;
        auto push = [&](const nlohmann::json& list, const Affine& parent) {
            if (!list.is_array()) throw GlbError("invalid node list");
            for (std::size_t i = list.size(); i-- > 0;) stack.emplace_back(as_index(list[i]), parent);
        };
        push(roots, Affine{});
        while (!stack.empty()) {
            const auto [id, parent] = stack.back();
            stack.pop_back();
            const auto& node = nodes.at(id);
            if (visited_[id]) throw GlbError("node " + std::to_string(id) + " is used twice in the scene");
            visited_[id] = true;
            const Affine world = parent * transform(node);
            if (const auto mesh = node.find("mesh"); mesh != node.end()) add_mesh(as_index(*mesh), world);
            if (const auto children = node.find("children"); children != node.end()) push(*children, world);
        }
    }

    void add_mesh(std::size_t mesh_index, const Affine& world) {
        for (const auto& primitive : array("meshes").at(mesh_index).at("primitives")) add_primitive(primitive, world);
    }

    void add_primitive(const nlohmann::json& primitive, const Affine& world) {
        const std::size_t mode = index(primitive, "mode", 4);
        if (mode < 4) return; // Points and lines
        if (mode > 6) throw GlbError("unknown primitive mode");
        const auto& attributes = primitive.at("attributes");
        const Accessor position = accessor(attributes.at("POSITION"), 3, 3);
        const std::size_t base = positions_->size(), count = position.count;
        if (count == 0) return;
        if (count >= std::numeric_limits<uint32_t>::max() - base) throw GlbError("the scene has too many vertices");

        const bool identity = world.is_identity();
        const double sign = world.determinant() < 0.0 ? -1.0 : 1.0;
        positions_->resize(base + count);
        for (std::size_t i = 0; i < count; ++i) {
            const Vec3f p{position.value(i, 0), position.value(i, 1), position.value(i, 2)};
            (*positions_)[base + i] = identity ? p : world.point(p);
        }

        // Triangle list, strips and fans expanded.
        std::vector<uint32_t> source;
        if (const auto it = primitive.find("indices"); it != primitive.end()) {
            const Accessor a = accessor(*it, 1, 1);
            if (a.component != kUbyte && a.component != kUshort && a.component != kUint) throw GlbError("invalid index type");
            source.resize(a.count);
            for (std::size_t i = 0; i < a.count; ++i) {
                source[i] = a.index(i);
                if (source[i] >= count)
                    throw GlbError("index " + std::to_string(source[i]) + " refers to a vertex that does not exist (" +
                                   std::to_string(count) + " vertices)");
            }
        } else {
            source.resize(count);
            for (std::size_t i = 0; i < count; ++i) source[i] = static_cast<uint32_t>(i);
        }
        const auto first = static_cast<uint32_t>(base);
        const std::size_t first_index = indices_->size();
        const std::size_t triangles = mode == 4 ? source.size() / 3 : source.size() < 3 ? 0 : source.size() - 2;
        indices_->resize(first_index + triangles * 3);
        uint32_t* out = indices_->data() + first_index;
        for (std::size_t t = 0; t < triangles; ++t, out += 3) {
            const std::size_t a = mode == 4 ? t * 3 : mode == 5 ? t : 0;
            const std::size_t b = mode == 4 ? a + 1 : t + 1, c = b + 1;
            const bool flip = (mode == 5 && t % 2 == 1) != (sign < 0.0); // A mirroring transform reverses the winding
            out[0] = first + source[a];
            out[1] = first + source[flip ? c : b];
            out[2] = first + source[flip ? b : c];
        }

        // A primitive without an attribute that another one has gets computed normals, zero UVs or white.
        auto attribute = [&](const char* name, std::size_t min_width, std::size_t max_width, auto&& store) {
            const auto it = attributes.find(name);
            if (it == attributes.end()) return false;
            const Accessor a = accessor(*it, min_width, max_width);
            if (a.count != count) throw GlbError(std::string(name) + " and POSITION have different lengths");
            for (std::size_t i = 0; i < count; ++i) store(i, a);
            return true;
        };
        normals_->resize(base + count);
        uvs_->resize(base + count);
        colors_->resize(base + count, Vec3f{1.0f, 1.0f, 1.0f});
        const bool has_normals = attribute("NORMAL", 3, 3, [&](std::size_t i, const Accessor& a) {
            const Vec3f n{a.value(i, 0), a.value(i, 1), a.value(i, 2)};
            (*normals_)[base + i] = identity ? n : world.normal(n, sign);
        });
        any_normals_ |= has_normals;
        any_uvs_ |= attribute("TEXCOORD_0", 2, 2, [&](std::size_t i, const Accessor& a) {
            (*uvs_)[base + i] = {a.value(i, 0), a.value(i, 1)};
        });
        any_colors_ |= attribute("COLOR_0", 3, 4, [&](std::size_t i, const Accessor& a) {
            (*colors_)[base + i] = {a.value(i, 0), a.value(i, 1), a.value(i, 2)};
        });
        if (!has_normals) {
            for (std::size_t i = first_index; i < indices_->size(); i += 3) {
                const uint32_t a = (*indices_)[i], b = (*indices_)[i + 1], c = (*indices_)[i + 2];
                const Vec3f n = cross((*positions_)[b] - (*positions_)[a], (*positions_)[c] - (*positions_)[a]);
                for (const uint32_t v : {a, b, c}) (*normals_)[v] = (*normals_)[v] + n;
            }
            for (std::size_t i = base; i < base + count; ++i) (*normals_)[i] = unit_or_up((*normals_)[i]);
        }
        if (material_name_.empty()) {
            if (const auto it = primitive.find("material"); it != primitive.end())
                material_name_ = array("materials").at(as_index(*it)).value("name", std::string{});
        }
    }

    const nlohmann::json& gltf_;
    const uint8_t* bin_;
    std::size_t bin_size_;
    std::vector<bool> visited_;
    std::shared_ptr<std::vector<Vec3f>> positions_ = std::make_shared<std::vector<Vec3f>>();
    std::shared_ptr<std::vector<Vec3f>> normals_ = std::make_shared<std::vector<Vec3f>>();
    std::shared_ptr<std::vector<Vec2f>> uvs_ = std::make_shared<std::vector<Vec2f>>();
    std::shared_ptr<std::vector<Vec3f>> colors_ = std::make_shared<std::vector<Vec3f>>();
    std::shared_ptr<std::vector<uint32_t>> indices_ = std::make_shared<std::vector<uint32_t>>();
    std::string material_name_;
    bool any_normals_ = false, any_uvs_ = false, any_colors_ = false;
};

// Runs `body`, turning any structural problem of the file into an error message.
template <class Body>
bool guard_glb(const std::string& path, std::string* error_out, Body&& body) {
    std::string why;
    try {
        body();
        return true;
    } catch (const GlbError& e) {
        why = e.what();
    } catch (const nlohmann::json::out_of_range&) {
        why = "a glTF property is missing or an index refers to an object that does not exist";
    } catch (const nlohmann::json::exception&) {
        why = "a glTF property has the wrong type";
    } catch (const std::out_of_range&) {
        why = "a glTF index refers to an object that does not exist";
    } catch (const std::bad_alloc&) {
        why = "the scene does not fit in memory";
    }
    if (error_out) *error_out = "Cannot read GLB " + path + ": " + why;
    return false;
}

} // namespace

bool inspect_scene_glb(const std::string& path, GlbSceneInfo& info, std::string* error_out) {
    std::vector<uint8_t> file;
    if (!read_file(path, file, error_out)) return false;
    return guard_glb(path, error_out, [&] {
        const uint8_t* bin = nullptr;
        std::size_t bin_size = 0;
        const auto gltf = open_glb(file, &bin, &bin_size);
        GlbSceneInfo out;
        if (gltf.contains("materials")) {
            for (const auto& material : gltf["materials"]) {
                if (material.contains("name") && material["name"].is_string())
                    out.material_slots.push_back(material["name"].get<std::string>());
            }
        }
        if (gltf.contains("images")) {
            for (const auto& image : gltf["images"]) out.embedded_images += image.contains("bufferView") ? 1u : 0u;
        }
        if (gltf.contains("textures")) out.textures = gltf["textures"].size();
        info = std::move(out);
    });
}

bool read_mesh_glb(const std::string& path,
                   PolyMesh& out_mesh,
                   std::string* error_out) {
    std::vector<uint8_t> file;
    if (!read_file(path, file, error_out)) return false;
    return guard_glb(path, error_out, [&] {
        const uint8_t* bin = nullptr;
        std::size_t bin_size = 0;
        const auto gltf = open_glb(file, &bin, &bin_size);
        out_mesh = GlbReader(gltf, bin, bin_size).read();
    });
}

bool synthesize_procedural_pbr_pngs(const std::string& material_preset,
                                    uint32_t size,
                                    std::vector<uint8_t>& out_albedo_png,
                                    std::vector<uint8_t>& out_normal_png) {
    const uint32_t S = std::clamp(size, 32u, 1024u);
    std::vector<float> height_map(static_cast<std::size_t>(S) * S, 0.5f);
    std::vector<uint8_t> albedo(static_cast<std::size_t>(S) * S * 4u, 255u);

    auto hash2 = [](uint32_t x, uint32_t y) -> float {
        uint32_t h = x * 374761393u + y * 668265263u;
        h = (h ^ (h >> 13u)) * 1274126177u;
        return static_cast<float>((h ^ (h >> 16u)) & 0xFFFFu) / 65535.0f;
    };

    for (uint32_t y = 0; y < S; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(S);
        for (uint32_t x = 0; x < S; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(S);
            const float grain = hash2(x, y);
            const std::size_t idx = static_cast<std::size_t>(y) * S + x;
            float r = 0.85f, g = 0.85f, b = 0.85f, h = 0.5f;

            if (material_preset == "asphalt") {
                const float agg = 0.86f + 0.24f * grain;
                const bool center_dash = (std::abs(u - 0.5f) < 0.025f) && (std::fmod(v * 4.0f, 1.0f) < 0.52f);
                const bool edge_line = (u < 0.04f || u > 0.96f);
                r = g = b = center_dash ? 0.92f : (edge_line ? 0.84f : 0.78f * agg);
                h = 0.45f + 0.18f * grain + (center_dash ? 0.04f : 0.0f);
            } else if (material_preset == "masonry") {
                const uint32_t row = static_cast<uint32_t>(v * 8.0f);
                const float fu = std::fmod(u * 4.0f + ((row & 1u) ? 0.5f : 0.0f), 1.0f);
                const float fv = std::fmod(v * 8.0f, 1.0f);
                const bool mortar = (fu < 0.05f || fv < 0.08f);
                const float tone = 0.88f + 0.12f * hash2(static_cast<uint32_t>(u * 4.0f), row);
                r = mortar ? 0.74f : 0.96f * tone;
                g = mortar ? 0.72f : 0.94f * tone;
                b = mortar ? 0.68f : 0.90f * tone;
                h = mortar ? 0.18f : (0.72f + 0.10f * grain);
            } else if (material_preset == "glass") {
                const float fu = std::fmod(u * 4.0f, 1.0f);
                const float fv = std::fmod(v * 4.0f, 1.0f);
                const bool mullion = (fu < 0.06f || fv < 0.07f);
                r = mullion ? 0.55f : (0.86f + 0.10f * v);
                g = mullion ? 0.58f : (0.90f + 0.08f * v);
                b = mullion ? 0.64f : (0.96f + 0.04f * v);
                h = mullion ? 0.82f : 0.35f;
            } else if (material_preset == "roof") {
                const uint32_t row = static_cast<uint32_t>(v * 10.0f);
                const float fu = std::fmod(u * 8.0f + ((row & 1u) ? 0.5f : 0.0f), 1.0f);
                const float fv = std::fmod(v * 10.0f, 1.0f);
                const bool seam = (fu < 0.06f || fv < 0.10f);
                const float tone = 0.86f + 0.14f * hash2(static_cast<uint32_t>(u * 8.0f), row);
                r = g = b = seam ? 0.68f : (0.94f * tone);
                h = seam ? 0.20f : (0.55f + 0.35f * fv);
            } else { // concrete / flagstones
                const float fu = std::fmod(u * 4.0f, 1.0f);
                const float fv = std::fmod(v * 4.0f, 1.0f);
                const bool joint = (fu < 0.035f || fv < 0.035f);
                r = g = b = joint ? 0.72f : (0.92f + 0.08f * grain);
                h = joint ? 0.22f : (0.62f + 0.08f * grain);
            }

            height_map[idx] = h;
            const std::size_t o = idx * 4u;
            albedo[o + 0] = static_cast<uint8_t>(std::clamp(r * 255.0f, 0.0f, 255.0f));
            albedo[o + 1] = static_cast<uint8_t>(std::clamp(g * 255.0f, 0.0f, 255.0f));
            albedo[o + 2] = static_cast<uint8_t>(std::clamp(b * 255.0f, 0.0f, 255.0f));
            albedo[o + 3] = 255u;
        }
    }

    // Derive crisp Tangent-Space Normal Map from procedural height_map via wrap-around finite differences
    std::vector<uint8_t> normal_rgba(static_cast<std::size_t>(S) * S * 4u, 255u);
    const float bump_str = 2.6f;
    for (uint32_t y = 0; y < S; ++y) {
        const uint32_t ym = (y + S - 1u) % S;
        const uint32_t yp = (y + 1u) % S;
        for (uint32_t x = 0; x < S; ++x) {
            const uint32_t xm = (x + S - 1u) % S;
            const uint32_t xp = (x + 1u) % S;
            const float dx = (height_map[static_cast<std::size_t>(y) * S + xp] - height_map[static_cast<std::size_t>(y) * S + xm]) * bump_str;
            const float dy = (height_map[static_cast<std::size_t>(yp) * S + x] - height_map[static_cast<std::size_t>(ym) * S + x]) * bump_str;
            const float nx = -dx, ny = -dy, nz = 1.0f;
            const float inv = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
            const std::size_t o = (static_cast<std::size_t>(y) * S + x) * 4u;
            normal_rgba[o + 0] = static_cast<uint8_t>(std::clamp((nx * inv * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            normal_rgba[o + 1] = static_cast<uint8_t>(std::clamp((ny * inv * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            normal_rgba[o + 2] = static_cast<uint8_t>(std::clamp((nz * inv * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            normal_rgba[o + 3] = 255u;
        }
    }

    return encode_png_rgba8(S, S, albedo.data(), out_albedo_png) &&
           encode_png_rgba8(S, S, normal_rgba.data(), out_normal_png);
}

} // namespace sx::io
