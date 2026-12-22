#include "viewport_internal.hpp"
#include "sx/core/city.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/world.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace sx::viewport::detail {

namespace {

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

bool contains(const std::string& text, const char* word) {
    return text.find(word) != std::string::npos;
}

bool is_plant(const InstancePrototype& p) {
    for (const char* word : {"tree", "shrub", "bush", "grass", "plant", "fern", "sapling", "undergrowth", "foliage"}) {
        if (contains(p.category, word)) return true;
    }
    return false;
}

void measure_prototype(ScenePrototype& proto) {
    Bounds3f b;
    for (const auto& v : proto.verts) b.expand({v.px, v.py, v.pz});
    proto.center = (b.min_pt + b.max_pt) * 0.5f;
    float r2 = 0.0f;
    for (const auto& v : proto.verts) {
        const Vec3f d = Vec3f{v.px, v.py, v.pz} - proto.center;
        r2 = std::max(r2, d.x * d.x + d.y * d.y + d.z * d.z);
    }
    proto.radius = std::max(0.05f, std::sqrt(r2));
    proto.height = std::max(0.05f, b.max_pt.y);
}

ScenePrototype prototype_from_mesh(const InstancePrototype& source) {
    ScenePrototype proto;
    proto.name = source.name.empty() ? "prototype_" + std::to_string(source.id) : source.name;
    const PolyMesh& mesh = *source.mesh;
    const auto& pos = *mesh.positions;
    const bool has_nrm = mesh.normals && mesh.normals->size() == pos.size();
    const bool has_uv = mesh.uvs && mesh.uvs->size() == pos.size();
    const bool has_col = mesh.colors && mesh.colors->size() == pos.size();
    const bool plant = is_plant(source) || contains(source.category, "log") || contains(source.category, "stump") ||
                       contains(mesh.material_name, "Tree");
    const bool rock = contains(source.category, "rock") || contains(source.category, "boulder") || contains(source.category, "ruin");
    const float material = plant ? 7.0f : (rock ? 8.0f : kObjectMaterial);
    const Vec3f fallback = plant ? Vec3f{0.22f, 0.38f, 0.16f} : Vec3f{0.52f, 0.50f, 0.47f};
    proto.verts.reserve(pos.size());
    for (std::size_t i = 0; i < pos.size(); ++i) {
        const Vec3f n = has_nrm ? (*mesh.normals)[i] : Vec3f{0.0f, 1.0f, 0.0f};
        const Vec2f uv = has_uv ? (*mesh.uvs)[i] : Vec2f{};
        const Vec3f c = has_col ? (*mesh.colors)[i] : fallback;
        proto.verts.push_back({pos[i].x, pos[i].y, pos[i].z, n.x, n.y, n.z, c.x, c.y, c.z, uv.x, uv.y,
                               material});
    }
    proto.inds.reserve(mesh.indices->size());
    for (std::size_t t = 0; t + 2 < mesh.indices->size(); t += 3) {
        const uint32_t a = (*mesh.indices)[t], b = (*mesh.indices)[t + 1], c = (*mesh.indices)[t + 2];
        if (a >= pos.size() || b >= pos.size() || c >= pos.size()) continue;
        proto.inds.insert(proto.inds.end(), {a, b, c});
    }
    append_mesh_lods(proto);
    return proto;
}

struct UnionFind {
    explicit UnionFind(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
    uint32_t find(uint32_t a) {
        while (parent[a] != a) a = parent[a] = parent[parent[a]];
        return a;
    }
    void join(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
    std::vector<uint32_t> parent;
};

} // namespace

Vec3f rotate_instance(const InstanceData& inst, const Vec3f& v) {
    const float cx = std::cos(inst.tilt_x), sx = std::sin(inst.tilt_x);
    const Vec3f a{v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx};
    const float cz = std::cos(inst.tilt_z), sz = std::sin(inst.tilt_z);
    const Vec3f b{a.x * cz - a.y * sz, a.x * sz + a.y * cz, a.z};
    const float cy = std::cos(inst.yaw), sy = std::sin(inst.yaw);
    return {b.x * cy - b.z * sy, b.y, b.x * sy + b.z * cy};
}

Vec3f instance_point(const InstanceData& inst, const Vec3f& local) {
    return Vec3f{inst.px, inst.py, inst.pz} +
           rotate_instance(inst, {local.x * inst.sx, local.y * inst.sy, local.z * inst.sz});
}

Vec3f instance_normal(const InstanceData& inst, const Vec3f& local) {
    const auto inv = [](float s) { return 1.0f / (std::abs(s) > 1e-6f ? s : 1e-6f); };
    return normalize(rotate_instance(inst, {local.x * inv(inst.sx), local.y * inv(inst.sy), local.z * inv(inst.sz)}));
}

// Lighter versions of a prototype. Large connected parts (trunk, rock) are simplified by merging vertices on a
// grid; small ones (leaf cards) are thinned out and the survivors enlarged, so the crown keeps its density.
void append_mesh_lods(ScenePrototype& proto) {
    const auto full = static_cast<uint32_t>(proto.inds.size());
    proto.lods.assign(1, {0u, full});
    if (full / 3u < 200u) return;

    Bounds3f bounds;
    for (const auto& v : proto.verts) bounds.expand({v.px, v.py, v.pz});
    const Vec3f size = bounds.max_pt - bounds.min_pt;
    const float extent = std::max({size.x, size.y, size.z, 1e-3f});

    // Connectivity by position: exporters often split vertices along hard edges.
    const auto vertex_count = static_cast<uint32_t>(proto.verts.size());
    UnionFind parts(vertex_count);
    {
        std::unordered_map<uint64_t, uint32_t> first;
        first.reserve(vertex_count);
        const float inv = 2000000.0f / extent;
        for (uint32_t i = 0; i < vertex_count; ++i) {
            const auto& v = proto.verts[i];
            const auto q = [&](float a, float lo) {
                return static_cast<uint64_t>(std::llround((a - lo) * inv)) & 0x1FFFFFull;
            };
            const uint64_t key = q(v.px, bounds.min_pt.x) | (q(v.py, bounds.min_pt.y) << 21u) |
                                 (q(v.pz, bounds.min_pt.z) << 42u);
            const auto [it, inserted] = first.emplace(key, i);
            if (!inserted) parts.join(it->second, i);
        }
        for (uint32_t t = 0; t + 2 < full; t += 3) {
            parts.join(proto.inds[t], proto.inds[t + 1]);
            parts.join(proto.inds[t], proto.inds[t + 2]);
        }
    }
    std::vector<Bounds3f> part_bounds(vertex_count);
    for (uint32_t i = 0; i < vertex_count; ++i) {
        part_bounds[parts.find(i)].expand({proto.verts[i].px, proto.verts[i].py, proto.verts[i].pz});
    }
    const auto is_small = [&](uint32_t part) {
        const Vec3f d = part_bounds[part].max_pt - part_bounds[part].min_pt;
        return std::max({d.x, d.y, d.z}) < extent * 0.18f;
    };

    struct Level { float keep; float cells; };
    constexpr Level levels[kMaxLods - 1u] = {{0.34f, 26.0f}, {0.09f, 10.0f}};
    for (const Level& level : levels) {
        const float cell = extent / level.cells;
        const float grow = 1.0f / std::sqrt(level.keep);
        std::vector<uint32_t> remap(vertex_count, UINT32_MAX);
        std::unordered_map<uint64_t, uint32_t> merged;
        const auto first_index = static_cast<uint32_t>(proto.inds.size());
        const auto target = [&](uint32_t i, uint32_t part, bool small) -> uint32_t {
            if (remap[i] != UINT32_MAX) return remap[i];
            Vertex3D v = proto.verts[i];
            if (small) {
                const Vec3f c = (part_bounds[part].min_pt + part_bounds[part].max_pt) * 0.5f;
                v.px = c.x + (v.px - c.x) * grow;
                v.py = c.y + (v.py - c.y) * grow;
                v.pz = c.z + (v.pz - c.z) * grow;
            } else {
                const auto q = [&](float a, float lo) { return static_cast<uint64_t>((a - lo) / cell) & 0xFFFFull; };
                const uint64_t key = q(v.px, bounds.min_pt.x) | (q(v.py, bounds.min_pt.y) << 16u) |
                                     (q(v.pz, bounds.min_pt.z) << 32u) |
                                     (static_cast<uint64_t>(v.nx > 0.0f) << 48u) |
                                     (static_cast<uint64_t>(v.ny > 0.0f) << 49u) |
                                     (static_cast<uint64_t>(v.nz > 0.0f) << 50u);
                const auto [it, inserted] = merged.emplace(key, static_cast<uint32_t>(proto.verts.size()));
                if (!inserted) return remap[i] = it->second;
            }
            proto.verts.push_back(v);
            return remap[i] = static_cast<uint32_t>(proto.verts.size() - 1u);
        };
        for (uint32_t t = 0; t + 2 < full; t += 3) {
            const uint32_t part = parts.find(proto.inds[t]);
            const bool small = is_small(part);
            if (small && hash_unit_f32(4177u, part, 5u) >= level.keep) continue;
            const uint32_t a = target(proto.inds[t], part, small);
            const uint32_t b = target(proto.inds[t + 1], part, small);
            const uint32_t c = target(proto.inds[t + 2], part, small);
            const auto at = [&](uint32_t i) { return Vec3f{proto.verts[i].px, proto.verts[i].py, proto.verts[i].pz}; };
            const Vec3f n = cross3(at(b) - at(a), at(c) - at(a));
            if (a == b || b == c || a == c || n.x * n.x + n.y * n.y + n.z * n.z < 1e-14f) continue;
            proto.inds.insert(proto.inds.end(), {a, b, c});
        }
        const auto count = static_cast<uint32_t>(proto.inds.size()) - first_index;
        // A level that barely helps, or that lost the shape, is not worth a draw call.
        if (count < 24u * 3u || count > proto.lods.back().index_count * 4u / 5u) {
            proto.inds.resize(first_index);
            continue;
        }
        proto.lods.push_back({first_index, count});
    }
}

void build_scene_instances(const GeometryContainer& geo, SceneMesh& scene) {
    std::vector<InstanceData> ungrouped;

    const auto builtin_tree = [&]() -> uint32_t {
        for (uint32_t i = 0; i < scene.prototypes.size(); ++i) {
            if (scene.prototypes[i].name == "SeedxelTree") return i;
        }
        ScenePrototype proto;
        proto.name = "SeedxelTree";
        build_tree_prototype_mesh(proto.verts, proto.inds);
        append_mesh_lods(proto);
        scene.prototypes.push_back(std::move(proto));
        return static_cast<uint32_t>(scene.prototypes.size() - 1u);
    };

    if (geo.instances && !geo.instances->empty()) {
        const auto& inst = *geo.instances;
        enum class Shape { None, Pine, Broadleaf, Shrub, Mesh };
        struct Source { Shape shape = Shape::None; uint32_t prototype = 0; float sway = 0.0f; };
        std::vector<Source> sources(inst.prototypes.size());
        std::unordered_map<uint32_t, uint32_t> by_id;
        for (uint32_t k = 0; k < inst.prototypes.size(); ++k) {
            const auto& p = inst.prototypes[k];
            by_id.emplace(p.id, k);
            Source& s = sources[k];
            // Kit pieces repeat the walls of the city buildings, which are drawn from the city data.
            if (p.category == "modular_piece" && geo.city && !geo.city->empty()) continue;
            if (p.mesh && p.mesh->vertex_count() > 0 && p.mesh->triangle_count() > 0) {
                s.shape = Shape::Mesh;
                s.sway = is_plant(p) && !contains(p.category, "dead") ? 1.0f : 0.0f;
            } else if (contains(p.category, "dead")) {
                s.shape = Shape::None; // no stand-in: the built-in tree is in leaf
            } else if (contains(p.category, "shrub")) {
                s.shape = Shape::Shrub;
            } else if (contains(p.category, "tree") || p.category.empty()) {
                const bool conifer = contains(p.name, "ine") || contains(p.name, "ypress") || contains(p.name, "onifer");
                s.shape = conifer || (p.category.empty() && p.id == 0u) ? Shape::Pine : Shape::Broadleaf;
            }
        }
        // Without a prototype table the id itself tells the species.
        const std::vector<Source> untabled = {{Shape::Pine}, {Shape::Broadleaf}, {Shape::Shrub}};
        std::vector<uint8_t> resolved(sources.size(), 0u);

        ungrouped.reserve(inst.count());
        for (std::size_t i = 0; i < inst.count(); ++i) {
            const uint32_t pid = i < inst.prototype_ids.size() ? inst.prototype_ids[i] : 0u;
            Source source;
            if (inst.prototypes.empty()) {
                if (pid < untabled.size()) source = untabled[pid];
            } else {
                const auto it = by_id.find(pid);
                if (it == by_id.end()) continue;
                Source& s = sources[it->second];
                if (s.shape == Shape::Mesh && !resolved[it->second]) {
                    s.prototype = static_cast<uint32_t>(scene.prototypes.size());
                    scene.prototypes.push_back(prototype_from_mesh(inst.prototypes[it->second]));
                    resolved[it->second] = 1u;
                }
                source = s;
            }
            if (source.shape == Shape::None) continue;

            const Vec3f s3 = inst.scale3_at(i);
            const Vec3f tilt = inst.tilt_at(i);
            const Vec3f& p = inst.positions[i];
            const float var = hash_unit_f32(9090u, static_cast<uint32_t>(i), 3u);
            InstanceData d{};
            d.px = p.x; d.py = p.y; d.pz = p.z;
            d.yaw = i < inst.yaw_radians.size() ? inst.yaw_radians[i] : 0.0f;
            d.sx = s3.x; d.sy = s3.y; d.sz = s3.z;
            d.tilt_x = tilt.x; d.tilt_z = tilt.z;
            Vec3f tint{1.0f, 1.0f, 1.0f};
            if (source.shape == Shape::Mesh) {
                d.prototype = source.prototype;
                d.sway = source.sway;
                if (source.sway > 0.0f) {
                    const float health = i < inst.health.size() ? std::clamp(inst.health[i], 0.0f, 1.0f) : 1.0f;
                    const float dry = std::max(0.0f, 0.35f - health) * 1.4f;
                    tint = Vec3f{1.0f + 0.45f * dry, 1.0f - 0.10f * dry, 1.0f - 0.45f * dry} * (0.90f + 0.20f * var);
                }
            } else {
                d.prototype = builtin_tree();
                d.sway = 1.0f;
                tint = {0.10f, 0.28f, 0.12f};
                if (source.shape == Shape::Broadleaf) {
                    tint = (var > 0.76f) ? Vec3f{0.58f, 0.34f, 0.10f}
                                         : Vec3f{0.16f + 0.08f * var, 0.38f + 0.06f * var, 0.12f};
                } else if (source.shape == Shape::Shrub) {
                    tint = {0.20f, 0.34f, 0.13f};
                    d.sx *= 0.32f; d.sy *= 0.32f; d.sz *= 0.32f;
                }
            }
            d.r = tint.x; d.g = tint.y; d.b = tint.z;
            ungrouped.push_back(d);
        }
    } else if (geo.points && geo.points->positions && !geo.points->positions->empty()) {
        const auto& pts = *geo.points->positions;
        const uint32_t tree = builtin_tree();
        ungrouped.reserve(pts.size());
        for (std::size_t i = 0; i < pts.size(); ++i) {
            const float raw = (geo.points->pscale && i < geo.points->pscale->size()) ? (*geo.points->pscale)[i] : 1.0f;
            const float s = std::clamp(raw, 0.3f, 2.5f);
            InstanceData d{};
            d.px = pts[i].x; d.py = pts[i].y; d.pz = pts[i].z;
            d.yaw = static_cast<float>(i % 64) * 0.1f;
            d.sx = d.sy = d.sz = s;
            d.prototype = tree;
            d.r = 0.14f; d.g = 0.34f; d.b = 0.14f;
            d.sway = 1.0f;
            ungrouped.push_back(d);
        }
    }

    for (auto& proto : scene.prototypes) measure_prototype(proto);

    // Group by prototype, keeping the source order inside each group.
    for (const auto& d : ungrouped) ++scene.prototypes[d.prototype].instance_count;
    uint32_t next = 0;
    for (auto& proto : scene.prototypes) {
        proto.first_instance = next;
        next += proto.instance_count;
    }
    std::vector<uint32_t> cursor;
    for (const auto& proto : scene.prototypes) cursor.push_back(proto.first_instance);
    scene.instances.resize(ungrouped.size());
    for (const auto& d : ungrouped) {
        scene.instances[cursor[d.prototype]++] = d;
        const auto& proto = scene.prototypes[d.prototype];
        scene.bounds.expand({d.px, d.py, d.pz});
        scene.bounds.expand({d.px, d.py + proto.height * d.sy, d.pz});
    }
}

} // namespace sx::viewport::detail
