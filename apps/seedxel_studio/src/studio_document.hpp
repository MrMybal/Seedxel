#pragma once

// The parts of the Studio that do not depend on a window: files, links, brush strokes, picking and playback.

#include "sx/core/city.hpp"
#include "sx/core/geometry.hpp"
#include "sx/core/paths.hpp"
#include "sx/graph/graph.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sx::studio {

// ---- Files. Paths are UTF-8. ----

// The previous file stays intact until the new content is completely written.
inline bool write_file_atomic(const std::string& path, const std::string& content, std::string* error = nullptr) {
    namespace fs = std::filesystem;
    const auto fail = [&](const std::string& why) {
        if (error) *error = why;
        return false;
    };
    const fs::path target = path_from_utf8(path);
    if (target.filename().empty()) return fail("no file name");
    fs::path temporary = target;
    temporary += ".tmp";
    std::error_code ec;
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) return fail("cannot write in this folder");
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        out.close();
        if (!out) {
            fs::remove(temporary, ec);
            return fail("the disk is full or the file cannot be written");
        }
    }
    fs::rename(temporary, target, ec);
    if (ec) {
        const std::string why = ec.message();
        fs::remove(temporary, ec);
        return fail(why);
    }
    return true;
}

inline std::optional<std::string> read_file(const std::string& path) {
    std::ifstream in(path_from_utf8(path), std::ios::binary);
    if (!in) return std::nullopt;
    return std::string(std::istreambuf_iterator<char>(in), {});
}

// ---- Links. An input accepts one link, so the input identifies it, whatever happens to the others. ----

inline uint64_t make_link_id(graph::NodeId to_node, uint32_t to_port) {
    return (uint64_t{1} << 63u) | (static_cast<uint64_t>(to_node) << 8u) | (to_port & 0xFFu);
}

inline bool remove_link(graph::Graph& graph, uint64_t link_id) {
    if ((link_id >> 63u) == 0u) return false;
    const auto node = static_cast<graph::NodeId>((link_id & ~(uint64_t{1} << 63u)) >> 8u);
    return graph.disconnect(node, static_cast<uint32_t>(link_id & 0xFFu));
}

// ---- Edits painted in the viewport ----

// The node that receives the edits: the output when it already has this type, else a new one placed after it.
inline graph::NodeId ensure_edit_node(graph::Graph& graph, const graph::OperatorRegistry& registry,
                                      const std::string& type, const std::string& name) {
    const graph::NodeId output = graph.output_node();
    const auto* current = graph.find_node(output);
    if (current && current->type == type) return output;
    const float x = current ? current->pos_x + 220.0f : 1120.0f, y = current ? current->pos_y : 120.0f;
    const graph::NodeId added = graph.add_node(type, registry, name, x, y);
    if (added == 0) return 0;
    if (current) graph.connect(output, 0, added, 0);
    graph.set_output_node(added);
    return added;
}

inline nlohmann::json json_list(const graph::Graph& graph, graph::NodeId id, const std::string& param) {
    const auto* node = graph.find_node(id);
    if (!node) return nlohmann::json::array();
    auto list = nlohmann::json::parse(graph::param_str(*node, param, "[]"), nullptr, false);
    return list.is_array() ? list : nlohmann::json::array();
}

inline bool append_to_json_list(graph::Graph& graph, graph::NodeId id, const std::string& param, nlohmann::json item) {
    auto list = json_list(graph, id, param);
    list.push_back(std::move(item));
    return graph.set_param(id, param, list.dump());
}

// Removes the last `count` items.
inline bool pop_from_json_list(graph::Graph& graph, graph::NodeId id, const std::string& param, std::size_t count) {
    auto list = json_list(graph, id, param);
    if (list.empty() || count == 0) return false;
    list.erase(list.end() - static_cast<std::ptrdiff_t>(std::min(count, list.size())), list.end());
    return graph.set_param(id, param, list.dump());
}

// ---- Picking ----

struct Ray {
    Vec3f origin, direction;
};

struct CameraBasis {
    Vec3f eye, forward, right, up;
    float tan_half = 1.0f;
};

inline CameraBasis camera_basis(const viewport::Camera3D& camera) {
    CameraBasis b;
    b.eye = camera.eye_position();
    b.forward = normalize(camera.target - b.eye);
    b.right = normalize(Vec3f{-b.forward.z, 0.0f, b.forward.x});
    b.up = {b.right.y * b.forward.z - b.right.z * b.forward.y, b.right.z * b.forward.x - b.right.x * b.forward.z,
            b.right.x * b.forward.y - b.right.y * b.forward.x};
    b.tan_half = std::tan(camera.fov_deg * 0.5f * 3.14159265f / 180.0f);
    return b;
}

// (u, v) in [0, 1] from the top left corner of the image.
inline Ray pixel_ray(const CameraBasis& b, float u, float v, float aspect) {
    const float x = (u * 2.0f - 1.0f) * aspect * b.tan_half, y = (1.0f - v * 2.0f) * b.tan_half;
    return {b.eye, normalize(b.forward + b.right * x + b.up * y)};
}

inline std::optional<Vec2f> project(const CameraBasis& b, const Vec3f& p, float aspect) {
    const Vec3f d = p - b.eye;
    const auto dot = [](const Vec3f& a, const Vec3f& c) { return a.x * c.x + a.y * c.y + a.z * c.z; };
    const float depth = dot(d, b.forward);
    if (depth < 0.1f) return std::nullopt;
    return Vec2f{0.5f + 0.5f * dot(d, b.right) / (depth * b.tan_half * aspect), 0.5f - 0.5f * dot(d, b.up) / (depth * b.tan_half)};
}

// CPU heights of a terrain, detached from the heightfield that a cook may be using on another thread.
struct TerrainHeights {
    FloatColumnPtr values;
    uint32_t width = 0, height = 0;
    float size_x = 0.0f, size_z = 0.0f;

    bool empty() const { return !values || width < 2 || height < 2 || values->size() < std::size_t{width} * height; }

    float at(float x, float z) const {
        const float gx = std::clamp(x / size_x, 0.0f, 1.0f) * static_cast<float>(width - 1u);
        const float gz = std::clamp(z / size_z, 0.0f, 1.0f) * static_cast<float>(height - 1u);
        const auto x0 = std::min(static_cast<uint32_t>(gx), width - 2u), z0 = std::min(static_cast<uint32_t>(gz), height - 2u);
        const float fx = gx - static_cast<float>(x0), fz = gz - static_cast<float>(z0);
        const float* row = values->data() + std::size_t{z0} * width + x0;
        return (row[0] * (1.0f - fx) + row[1] * fx) * (1.0f - fz) + (row[width] * (1.0f - fx) + row[width + 1u] * fx) * fz;
    }
};

// First point of the relief along the ray.
inline std::optional<Vec3f> pick_terrain(const TerrainHeights& terrain, const Ray& ray) {
    if (terrain.empty()) return std::nullopt;
    // Part of the ray above the footprint of the terrain.
    float t0 = 0.0f, t1 = 1e6f;
    const auto clip = [&](float origin, float direction, float size) {
        if (std::abs(direction) < 1e-7f) return origin >= 0.0f && origin <= size;
        const float a = -origin / direction, b = (size - origin) / direction;
        t0 = std::max(t0, std::min(a, b));
        t1 = std::min(t1, std::max(a, b));
        return t0 < t1;
    };
    if (!clip(ray.origin.x, ray.direction.x, terrain.size_x) || !clip(ray.origin.z, ray.direction.z, terrain.size_z)) return std::nullopt;
    const auto above = [&](float t) {
        const Vec3f p = ray.origin + ray.direction * t;
        return p.y - terrain.at(p.x, p.z);
    };
    if (above(t0) < 0.0f) return std::nullopt; // enters through the side of the terrain
    const float cell = std::min(terrain.size_x / static_cast<float>(terrain.width - 1u), terrain.size_z / static_cast<float>(terrain.height - 1u));
    const float step = std::max(cell * 0.5f, (t1 - t0) / 8192.0f);
    for (float t = t0; t < t1; t += step) {
        const float next = std::min(t + step, t1);
        if (above(next) > 0.0f) continue;
        float lo = t, hi = next;
        for (int i = 0; i < 24; ++i) {
            const float mid = 0.5f * (lo + hi);
            (above(mid) > 0.0f ? lo : hi) = mid;
        }
        return ray.origin + ray.direction * hi;
    }
    return std::nullopt;
}

// Section height for the renderer, which counts from the lowest building, so that the building nearest to the view
// centre is cut `height` metres above its own ground floor.
inline float section_height_at(const GeometryContainer& geo, float x, float z, float height) {
    const auto base = viewport::Vulkan3DRenderer::section_base(geo);
    if (!(height > 0.0f) || !base) return height;
    float best = std::numeric_limits<float>::max(), ground = *base;
    for (const auto& b : geo.city->buildings) {
        const float d = std::hypot(b.center.x - x, b.center.z - z);
        if (b.is_destroyed || d >= best) continue;
        best = d;
        ground = b.center.y;
    }
    return ground - *base + height;
}

// ---- Destruction playback ----

inline uint32_t destruction_frame_count(const DestructionScene& scene) {
    return scene.pieces.empty() ? 0u : static_cast<uint32_t>(scene.frame_transforms.size() / scene.pieces.size());
}

// Rotation of SimFrameTransform: about X, then Y, then Z.
inline Vec3f rotate_xyz(const Vec3f& v, const Vec3f& r) {
    const float cx = std::cos(r.x), sx = std::sin(r.x), cy = std::cos(r.y), sy = std::sin(r.y), cz = std::cos(r.z), sz = std::sin(r.z);
    const Vec3f a{v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx};
    const Vec3f b{a.x * cy + a.z * sy, a.y, -a.x * sy + a.z * cy};
    return {b.x * cz - b.y * sz, b.x * sz + b.y * cz, b.z};
}

// Every piece at its place in a baked frame. `output` is the mesh the operators made: what it holds besides the ruins,
// which come last in it, stays.
inline std::shared_ptr<PolyMesh> destruction_frame_mesh(const DestructionScene& scene, uint32_t frame, const PolyMesh* output = nullptr) {
    const uint32_t frames = destruction_frame_count(scene);
    if (frames == 0) return nullptr;
    const SimFrameTransform* pose = scene.frame_transforms.data() + std::size_t{std::min(frame, frames - 1u)} * scene.pieces.size();
    auto positions = std::make_shared<std::vector<Vec3f>>();
    auto normals = std::make_shared<std::vector<Vec3f>>();
    auto uvs = std::make_shared<std::vector<Vec2f>>();
    auto colors = std::make_shared<std::vector<Vec3f>>();
    auto indices = std::make_shared<std::vector<uint32_t>>();
    const PolyMesh* ruins = scene.baked_ruins_mesh.get();
    if (output && output->positions && output->indices && ruins && ruins->positions && !ruins->positions->empty() &&
        output->positions->size() > ruins->positions->size()) {
        const auto& all = *output->positions;
        const std::size_t kept = all.size() - ruins->positions->size();
        const auto same = [](const Vec3f& a, const Vec3f& b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
        if (std::equal(ruins->positions->begin(), ruins->positions->end(), all.begin() + static_cast<std::ptrdiff_t>(kept), same)) {
            const auto copy = [&](const auto& from, auto& to, const auto& missing) {
                if (from && from->size() >= kept) to.assign(from->begin(), from->begin() + static_cast<std::ptrdiff_t>(kept));
                else to.assign(kept, missing);
            };
            copy(output->positions, *positions, Vec3f{});
            copy(output->normals, *normals, Vec3f{0, 1, 0});
            copy(output->uvs, *uvs, Vec2f{});
            copy(output->colors, *colors, Vec3f{0.58f, 0.55f, 0.50f});
            for (std::size_t t = 0; t + 2 < output->indices->size(); t += 3) {
                const uint32_t* tri = output->indices->data() + t;
                if (tri[0] < kept && tri[1] < kept && tri[2] < kept) indices->insert(indices->end(), tri, tri + 3);
            }
        }
    }
    for (std::size_t p = 0; p < scene.pieces.size(); ++p) {
        const FracturePiece& piece = scene.pieces[p];
        const auto base = static_cast<uint32_t>(positions->size());
        const std::size_t count = piece.local_positions.size();
        for (std::size_t i = 0; i < count; ++i) {
            positions->push_back(pose[p].pos + rotate_xyz(piece.local_positions[i], pose[p].rot_rad));
            normals->push_back(rotate_xyz(i < piece.local_normals.size() ? piece.local_normals[i] : Vec3f{0, 1, 0}, pose[p].rot_rad));
            uvs->push_back(i < piece.local_uvs.size() ? piece.local_uvs[i] : Vec2f{});
            colors->push_back(i < piece.local_colors.size() ? piece.local_colors[i] : Vec3f{0.58f, 0.55f, 0.50f});
        }
        for (std::size_t t = 0; t + 2 < piece.local_indices.size(); t += 3) {
            const uint32_t a = piece.local_indices[t], b = piece.local_indices[t + 1], c = piece.local_indices[t + 2];
            if (a < count && b < count && c < count) indices->insert(indices->end(), {base + a, base + b, base + c});
        }
    }
    if (indices->empty()) return nullptr;
    auto mesh = std::make_shared<PolyMesh>();
    mesh->positions = positions;
    mesh->normals = normals;
    mesh->uvs = uvs;
    mesh->colors = colors;
    mesh->indices = indices;
    mesh->material_name = output ? output->material_name : ruins ? ruins->material_name : "SeedxelRuins";
    return mesh;
}

} // namespace sx::studio
