#include "sx/ops/geo_ops.hpp"
#include "sx/core/building_geometry.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/tree_mesh.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace sx::ops {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

float dot3(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

float len3(const Vec3f& a) { return std::sqrt(dot3(a, a)); }

// Albedo given to vertices of a mesh without a colors column when it is combined with a coloured mesh
// (the neutral grey the viewport uses for uncoloured meshes).
constexpr Vec3f kDefaultVertexColor{0.66f, 0.68f, 0.72f};

// Triangle index list of a mesh: its index buffer, or 0, 1, 2, ... for an un-indexed triangle list.
Uint32ColumnPtr resolve_triangle_indices(const PolyMesh& m) {
    if (m.indices) return m.indices;
    auto seq = std::make_shared<std::vector<uint32_t>>();
    const std::size_t nv = m.positions ? (m.positions->size() / 3u) * 3u : 0u;
    seq->reserve(nv);
    for (std::size_t i = 0; i < nv; ++i) seq->push_back(static_cast<uint32_t>(i));
    return seq;
}

// Makes room for `extra` more elements without giving up the geometric growth of the vector (an exact
// reserve per appended mesh reallocates on every append, which is quadratic over many copies).
template <typename T>
void grow_for(std::vector<T>& v, std::size_t extra) {
    const std::size_t need = v.size() + extra;
    if (need > v.capacity()) v.reserve(std::max(need, v.capacity() * 2u));
}

// Appends `src`, scaled, then rotated by `yaw` about +Y, then translated, to the destination buffers.
// - Normals are transformed by the inverse scale (so they stay perpendicular under non-uniform scale).
// - A mirroring scale (negative determinant) reverses the triangle winding so faces keep pointing outward.
// - A mesh without an index buffer is read as a triangle list; triangles with out-of-range indices are dropped.
// - `dcol` (optional) receives the colors column: it is either empty or as long as `dp`. It is created, and
//   backfilled with the default colour, the first time a coloured mesh is appended.
// Returns false (and leaves the destination untouched) for a zero or non-finite scale, or when the result
// would no longer fit 32-bit indices.
bool append_mesh(std::vector<Vec3f>& dp,
                 std::vector<Vec3f>& dn,
                 std::vector<Vec2f>& duv,
                 std::vector<uint32_t>& di,
                 const PolyMesh& src,
                 const Vec3f& offset = {0, 0, 0},
                 float yaw = 0.0f,
                 const Vec3f& scale = {1, 1, 1},
                 std::vector<Vec3f>* dcol = nullptr,
                 std::string* err = nullptr) {
    if (!src.positions || src.positions->empty()) return true; // Nothing to append
    const float det = scale.x * scale.y * scale.z;
    if (!std::isfinite(det) || std::abs(scale.x) < 1e-12f || std::abs(scale.y) < 1e-12f || std::abs(scale.z) < 1e-12f) {
        if (err) *err = "scale components must be finite and non-zero";
        return false;
    }
    const auto& sp = *src.positions;
    if (dp.size() + sp.size() > 0xFFFFFFFFull) {
        if (err) *err = "the combined mesh would exceed the 32-bit vertex index range";
        return false;
    }
    const Uint32ColumnPtr src_idx = resolve_triangle_indices(src);
    const uint32_t base = static_cast<uint32_t>(dp.size());
    const float c = std::cos(yaw), s = std::sin(yaw);
    const Vec3f inv_scale{1.0f / scale.x, 1.0f / scale.y, 1.0f / scale.z};
    const bool has_n = src.normals && src.normals->size() == sp.size();
    const bool has_uv = src.uvs && src.uvs->size() == sp.size();
    const bool has_col = src.colors && src.colors->size() == sp.size();
    if (dcol && has_col && dcol->size() < dp.size()) dcol->resize(dp.size(), kDefaultVertexColor);
    const bool write_col = dcol && (has_col || !dcol->empty());

    grow_for(dp, sp.size());
    grow_for(dn, sp.size());
    grow_for(duv, sp.size());
    if (write_col) grow_for(*dcol, sp.size());
    for (std::size_t i = 0; i < sp.size(); ++i) {
        const float x = sp[i].x * scale.x, y = sp[i].y * scale.y, z = sp[i].z * scale.z;
        dp.push_back({offset.x + x * c - z * s, offset.y + y, offset.z + x * s + z * c});
        const Vec3f n0 = has_n ? (*src.normals)[i] : Vec3f{0.0f, 1.0f, 0.0f};
        const Vec3f n{n0.x * inv_scale.x, n0.y * inv_scale.y, n0.z * inv_scale.z};
        dn.push_back(normalize({n.x * c - n.z * s, n.y, n.x * s + n.z * c}));
        duv.push_back(has_uv ? (*src.uvs)[i] : Vec2f{0.0f, 0.0f});
        if (write_col) dcol->push_back(has_col ? (*src.colors)[i] : kDefaultVertexColor);
    }

    const auto& si = *src_idx;
    const bool mirrored = det < 0.0f;
    grow_for(di, si.size());
    for (std::size_t t = 0; t + 2 < si.size(); t += 3) {
        const uint32_t i0 = si[t], i1 = si[t + 1], i2 = si[t + 2];
        if (i0 >= sp.size() || i1 >= sp.size() || i2 >= sp.size()) continue;
        di.push_back(base + i0);
        di.push_back(base + (mirrored ? i2 : i1));
        di.push_back(base + (mirrored ? i1 : i2));
    }
    return true;
}

std::shared_ptr<PolyMesh> make_box_mesh(float sx, float sy, float sz) {
    auto p = std::make_shared<std::vector<Vec3f>>();
    auto n = std::make_shared<std::vector<Vec3f>>();
    auto uv = std::make_shared<std::vector<Vec2f>>();
    auto idx = std::make_shared<std::vector<uint32_t>>();
    const float hx = sx * 0.5f, hy = sy * 0.5f, hz = sz * 0.5f;
    struct Face { Vec3f nrm; Vec3f v[4]; };
    const Face faces[6] = {
        {{0, 0, 1},  {{-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz}}},
        {{0, 0, -1}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, hy, -hz}, {hx, hy, -hz}}},
        {{1, 0, 0},  {{hx, -hy, hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}}},
        {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, -hy, hz}, {-hx, hy, hz}, {-hx, hy, -hz}}},
        {{0, 1, 0},  {{-hx, hy, hz}, {hx, hy, hz}, {hx, hy, -hz}, {-hx, hy, -hz}}},
        {{0, -1, 0}, {{-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {-hx, -hy, hz}}},
    };
    for (const auto& f : faces) {
        const uint32_t b = static_cast<uint32_t>(p->size());
        for (int k = 0; k < 4; ++k) { p->push_back(f.v[k]); n->push_back(f.nrm); }
        uv->push_back({0, 0}); uv->push_back({1, 0}); uv->push_back({1, 1}); uv->push_back({0, 1});
        idx->push_back(b); idx->push_back(b + 1); idx->push_back(b + 2);
        idx->push_back(b); idx->push_back(b + 2); idx->push_back(b + 3);
    }
    auto m = std::make_shared<PolyMesh>();
    m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
    m->material_name = "SeedxelPrimitive";
    m->residency = BufferResidency::CpuOnly;
    return m;
}

std::shared_ptr<PolyMesh> make_cylinder_mesh(float radius, float height, uint32_t segs) {
    segs = std::clamp(segs, 4u, 64u);
    auto p = std::make_shared<std::vector<Vec3f>>();
    auto n = std::make_shared<std::vector<Vec3f>>();
    auto uv = std::make_shared<std::vector<Vec2f>>();
    auto idx = std::make_shared<std::vector<uint32_t>>();
    const float hh = height * 0.5f;
    for (uint32_t i = 0; i <= segs; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(segs);
        const float a = u * kTwoPi;
        const float ca = std::cos(a), sa = std::sin(a);
        p->push_back({ca * radius, -hh, sa * radius}); n->push_back({ca, 0.0f, sa}); uv->push_back({u, 0.0f});
        p->push_back({ca * radius,  hh, sa * radius}); n->push_back({ca, 0.0f, sa}); uv->push_back({u, 1.0f});
    }
    for (uint32_t i = 0; i < segs; ++i) {
        const uint32_t b = i * 2u;
        idx->push_back(b); idx->push_back(b + 1); idx->push_back(b + 3);
        idx->push_back(b); idx->push_back(b + 3); idx->push_back(b + 2);
    }
    auto m = std::make_shared<PolyMesh>();
    m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
    m->material_name = "SeedxelCylinder";
    m->residency = BufferResidency::CpuOnly;
    return m;
}

} // namespace

void register_geo_operators(graph::OperatorRegistry& reg) {
    using namespace graph;

    // 1. mesh.primitive
    reg.register_op({
        "mesh.primitive",
        "Geometry",
        "Generates a procedural primitive PolyMesh (box, cylinder, sphere), wound counter-clockwise seen from outside. The cylinder is an open tube of diameter size_x and height size_y; the sphere has diameter size_x.",
        0,
        1,
        {
            {"shape", "Shape", "box, cylinder, or sphere", std::string("box")},
            {"size_x", "Size X (m)", "Width or radius*2", 2.0},
            {"size_y", "Size Y (m)", "Height", 2.0},
            {"size_z", "Size Z (m)", "Depth", 2.0},
            {"segments", "Segments", "Tessellation segments for cylinder/sphere", int64_t{16}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const std::string shape = param_str(node, "shape", "box");
            const float sx = static_cast<float>(std::max(0.01, param_f64(node, "size_x", 2.0)));
            const float sy = static_cast<float>(std::max(0.01, param_f64(node, "size_y", 2.0)));
            const float sz = static_cast<float>(std::max(0.01, param_f64(node, "size_z", 2.0)));
            const uint32_t segs = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "segments", 16), 4, 64));

            if (shape == "cylinder") {
                res.output.mesh = make_cylinder_mesh(sx * 0.5f, sy, segs);
            } else if (shape == "sphere") {
                auto p = std::make_shared<std::vector<Vec3f>>();
                auto n = std::make_shared<std::vector<Vec3f>>();
                auto uv = std::make_shared<std::vector<Vec2f>>();
                auto idx = std::make_shared<std::vector<uint32_t>>();
                const uint32_t rings = std::max(4u, segs / 2u);
                const float r = sx * 0.5f;
                for (uint32_t y = 0; y <= rings; ++y) {
                    const float v = static_cast<float>(y) / static_cast<float>(rings);
                    const float phi = v * kPi;
                    for (uint32_t x = 0; x <= segs; ++x) {
                        const float u = static_cast<float>(x) / static_cast<float>(segs);
                        const float th = u * kTwoPi;
                        const Vec3f dir{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
                        p->push_back(dir * r);
                        n->push_back(dir);
                        uv->push_back({u, v});
                    }
                }
                const uint32_t row = segs + 1u;
                for (uint32_t y = 0; y < rings; ++y) {
                    for (uint32_t x = 0; x < segs; ++x) {
                        const uint32_t a = y * row + x;
                        const uint32_t b = a + row;
                        // Counter-clockwise seen from outside, like the box and the cylinder.
                        idx->push_back(a); idx->push_back(a + 1); idx->push_back(b);
                        idx->push_back(a + 1); idx->push_back(b + 1); idx->push_back(b);
                    }
                }
                auto m = std::make_shared<PolyMesh>();
                m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
                m->material_name = "SeedxelSphere";
                m->residency = BufferResidency::CpuOnly;
                res.output.mesh = std::move(m);
            } else if (shape == "box") {
                res.output.mesh = make_box_mesh(sx, sy, sz);
            } else {
                res.error = "mesh.primitive: unknown shape '" + shape + "' (box, cylinder, sphere)";
                return res;
            }
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. mesh.transform
    reg.register_op({
        "mesh.transform",
        "Geometry",
        "Scales, then rotates (Y yaw), then translates a PolyMesh. Normals follow the inverse scale, a mirroring scale flips the winding, and vertex colors are kept. Scale components must be non-zero.",
        1,
        1,
        {
            {"tx", "Translate X", "X offset (m)", 0.0},
            {"ty", "Translate Y", "Y offset (m)", 0.0},
            {"tz", "Translate Z", "Z offset (m)", 0.0},
            {"yaw_deg", "Yaw (deg)", "Rotation around Y axis in degrees", 0.0},
            {"sx", "Scale X", "X scale", 1.0},
            {"sy", "Scale Y", "Y scale", 1.0},
            {"sz", "Scale Z", "Z scale", 1.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].mesh || !inputs[0].mesh->positions) {
                res.error = "mesh.transform requires a PolyMesh on input 0";
                return res;
            }
            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto col = std::make_shared<std::vector<Vec3f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            const Vec3f off{
                static_cast<float>(param_f64(node, "tx", 0.0)),
                static_cast<float>(param_f64(node, "ty", 0.0)),
                static_cast<float>(param_f64(node, "tz", 0.0)),
            };
            const float yaw = static_cast<float>(param_f64(node, "yaw_deg", 0.0)) * kPi / 180.0f;
            const Vec3f sc{
                static_cast<float>(param_f64(node, "sx", 1.0)),
                static_cast<float>(param_f64(node, "sy", 1.0)),
                static_cast<float>(param_f64(node, "sz", 1.0)),
            };
            if (!std::isfinite(off.x) || !std::isfinite(off.y) || !std::isfinite(off.z) || !std::isfinite(yaw)) {
                res.error = "mesh.transform: translation and yaw must be finite";
                return res;
            }
            std::string err;
            if (!append_mesh(*p, *n, *uv, *idx, *inputs[0].mesh, off, yaw, sc, col.get(), &err)) {
                res.error = "mesh.transform: " + err;
                return res;
            }
            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            if (!col->empty()) m->colors = col;
            m->material_name = inputs[0].mesh->material_name;
            m->residency = BufferResidency::CpuOnly;
            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 3. mesh.merge (Combines 2 PolyMeshes cleanly)
    reg.register_op({
        "mesh.merge",
        "Geometry",
        "Merges two PolyMesh inputs into a single combined PolyMesh (vertex colors are kept; a mesh without colors gets neutral grey when the other one has them).",
        2,
        1,
        {},
        [](const NodeInstance&, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto col = std::make_shared<std::vector<Vec3f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            std::string mat = "SeedxelMerged";
            for (const auto& inp : inputs) {
                if (inp.mesh) {
                    std::string err;
                    if (!append_mesh(*p, *n, *uv, *idx, *inp.mesh, {0, 0, 0}, 0.0f, {1, 1, 1}, col.get(), &err)) {
                        res.error = "mesh.merge: " + err;
                        return res;
                    }
                    if (!inp.mesh->material_name.empty()) mat = inp.mesh->material_name;
                }
            }
            if (p->empty()) {
                res.error = "mesh.merge received no PolyMesh geometry";
                return res;
            }
            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            if (!col->empty()) m->colors = col;
            m->material_name = mat;
            m->residency = BufferResidency::CpuOnly;
            res.output = inputs.empty() ? GeometryContainer{} : inputs[0];
            res.output.mesh = std::move(m);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 4. mesh.extrude (Per-face normal extrusion with inset/taper!)
    reg.register_op({
        "mesh.extrude",
        "Geometry",
        "Extrudes every triangle face along its normal by distance_m with optional inset taper (Houdini PolyExtrude SOP).",
        1,
        1,
        {
            {"distance_m", "Extrude Distance (m)", "Extrusion length along face normal", 0.5},
            {"inset", "Inset Factor (0..0.9)", "Shrinks extruded cap toward face centroid", 0.15},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].mesh || !inputs[0].mesh->positions) {
                res.error = "mesh.extrude requires a PolyMesh on input 0";
                return res;
            }
            const float dist = static_cast<float>(param_f64(node, "distance_m", 0.5));
            const float inset = static_cast<float>(std::clamp(param_f64(node, "inset", 0.15), 0.0, 0.9));
            if (!std::isfinite(dist)) {
                res.error = "mesh.extrude: distance_m must be finite";
                return res;
            }
            const auto& sp = *inputs[0].mesh->positions;
            const Uint32ColumnPtr src_idx = resolve_triangle_indices(*inputs[0].mesh);
            const auto& si = *src_idx;
            const bool has_col = inputs[0].mesh->colors && inputs[0].mesh->colors->size() == sp.size();
            // 15 output vertices per input triangle: the index range must stay within 32 bits.
            if (si.size() / 3u > 0xFFFFFFFFull / 15u) {
                res.error = "mesh.extrude: the input mesh has too many triangles";
                return res;
            }

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto col = std::make_shared<std::vector<Vec3f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            for (std::size_t t = 0; t + 2 < si.size(); t += 3) {
                if (si[t] >= sp.size() || si[t + 1] >= sp.size() || si[t + 2] >= sp.size()) continue;
                const Vec3f a = sp[si[t]], b = sp[si[t + 1]], c = sp[si[t + 2]];
                const Vec3f fn = normalize(cross3(b - a, c - a));
                const Vec3f ctr = (a + b + c) * (1.0f / 3.0f);
                const Vec3f ea = a + (ctr - a) * inset + fn * dist;
                const Vec3f eb = b + (ctr - b) * inset + fn * dist;
                const Vec3f ec = c + (ctr - c) * inset + fn * dist;

                // Extruded cap
                const uint32_t cb = static_cast<uint32_t>(p->size());
                p->push_back(ea); p->push_back(eb); p->push_back(ec);
                n->push_back(fn); n->push_back(fn); n->push_back(fn);
                uv->push_back({0, 0}); uv->push_back({1, 0}); uv->push_back({0.5f, 1});
                idx->push_back(cb); idx->push_back(cb + 1); idx->push_back(cb + 2);

                // Every new vertex keeps the color of the input vertex it comes from.
                Vec3f tri_col[3] = {kDefaultVertexColor, kDefaultVertexColor, kDefaultVertexColor};
                if (has_col) {
                    const auto& sc = *inputs[0].mesh->colors;
                    tri_col[0] = sc[si[t]]; tri_col[1] = sc[si[t + 1]]; tri_col[2] = sc[si[t + 2]];
                    col->push_back(tri_col[0]); col->push_back(tri_col[1]); col->push_back(tri_col[2]);
                }

                // 3 extruded side quads
                const Vec3f base_v[3] = {a, b, c};
                const Vec3f top_v[3] = {ea, eb, ec};
                for (int e = 0; e < 3; ++e) {
                    const Vec3f& v0 = base_v[e];
                    const Vec3f& v1 = base_v[(e + 1) % 3];
                    const Vec3f& v2 = top_v[(e + 1) % 3];
                    const Vec3f& v3 = top_v[e];
                    const Vec3f sn = normalize(cross3(v1 - v0, v3 - v0));
                    const uint32_t sb = static_cast<uint32_t>(p->size());
                    p->push_back(v0); p->push_back(v1); p->push_back(v2); p->push_back(v3);
                    for (int k = 0; k < 4; ++k) n->push_back(sn);
                    uv->push_back({0, 0}); uv->push_back({1, 0}); uv->push_back({1, 1}); uv->push_back({0, 1});
                    if (has_col) {
                        col->push_back(tri_col[e]); col->push_back(tri_col[(e + 1) % 3]);
                        col->push_back(tri_col[(e + 1) % 3]); col->push_back(tri_col[e]);
                    }
                    idx->push_back(sb); idx->push_back(sb + 1); idx->push_back(sb + 2);
                    idx->push_back(sb); idx->push_back(sb + 2); idx->push_back(sb + 3);
                }
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            if (has_col) m->colors = col;
            m->material_name = inputs[0].mesh->material_name;
            m->residency = BufferResidency::CpuOnly;
            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 5. mesh.uv_box (Automatic world-space triplanar/box UV projection)
    reg.register_op({
        "mesh.uv_box",
        "Geometry",
        "Generates box-projected UVs in world-space meters. Every triangle is projected along the dominant axis of its own plane, so no triangle is stretched across two projections; vertices shared by triangles of different axes are split.",
        1,
        1,
        {
            {"tile_size_m", "UV Tile Size (m)", "World meters per 1.0 UV tile", 2.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].mesh || !inputs[0].mesh->positions) {
                res.error = "mesh.uv_box requires a PolyMesh on input 0";
                return res;
            }
            const float inv = 1.0f / static_cast<float>(std::max(0.01, param_f64(node, "tile_size_m", 2.0)));
            const PolyMesh& src = *inputs[0].mesh;
            const auto& sp = *src.positions;
            const Uint32ColumnPtr src_idx = resolve_triangle_indices(src);
            const auto& si = *src_idx;
            const bool has_n = src.normals && src.normals->size() == sp.size();
            const bool has_col = src.colors && src.colors->size() == sp.size();

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto col = std::make_shared<std::vector<Vec3f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            p->reserve(sp.size());
            n->reserve(sp.size());
            uv->reserve(sp.size());
            idx->reserve(si.size());
            // One output vertex per (input vertex, projection axis) in use.
            std::vector<std::array<uint32_t, 3>> split(sp.size(), {UINT32_MAX, UINT32_MAX, UINT32_MAX});
            for (std::size_t t = 0; t + 2 < si.size(); t += 3) {
                if (si[t] >= sp.size() || si[t + 1] >= sp.size() || si[t + 2] >= sp.size()) continue;
                const Vec3f fn = cross3(sp[si[t + 1]] - sp[si[t]], sp[si[t + 2]] - sp[si[t]]);
                const float ax = std::abs(fn.x), ay = std::abs(fn.y), az = std::abs(fn.z);
                const std::size_t axis = (ay >= ax && ay >= az) ? 1u : (ax >= az ? 0u : 2u);
                for (std::size_t k = 0; k < 3; ++k) {
                    const uint32_t v = si[t + k];
                    uint32_t& id = split[v][axis];
                    if (id == UINT32_MAX) {
                        id = static_cast<uint32_t>(p->size());
                        const Vec3f& q = sp[v];
                        p->push_back(q);
                        n->push_back(has_n ? (*src.normals)[v] : normalize(fn));
                        if (has_col) col->push_back((*src.colors)[v]);
                        if (axis == 1u) uv->push_back({q.x * inv, q.z * inv});
                        else if (axis == 0u) uv->push_back({q.z * inv, q.y * inv});
                        else uv->push_back({q.x * inv, q.y * inv});
                    }
                    idx->push_back(id);
                }
            }
            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            if (has_col) m->colors = col;
            m->material_name = src.material_name;
            m->residency = BufferResidency::CpuOnly;
            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 6. mesh.decimate_lod (Spatial vertex clustering LOD generator!)
    reg.register_op({
        "mesh.decimate_lod",
        "Geometry",
        "Decimates a PolyMesh by spatial vertex clustering to generate game LODs (LOD1/LOD2/LOD3). Triangles that become identical are kept once, normals are rebuilt from the simplified surface (hard edges above 60 degrees stay hard), and lod_output_tris is 0 when the whole mesh fits in one cell.",
        1,
        1,
        {
            {"cell_size_m", "Voxel Cell Size (m)", "Larger cells yield stronger triangle reduction", 1.5},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].mesh || !inputs[0].mesh->positions) {
                res.error = "mesh.decimate_lod requires a PolyMesh on input 0";
                return res;
            }
            const float cell = static_cast<float>(std::clamp(param_f64(node, "cell_size_m", 1.5), 0.05, 50.0));
            const float inv = 1.0f / cell;
            const auto& sp = *inputs[0].mesh->positions;
            const Uint32ColumnPtr src_idx = resolve_triangle_indices(*inputs[0].mesh);
            const auto& si = *src_idx;
            const bool has_uv = inputs[0].mesh->uvs && inputs[0].mesh->uvs->size() == sp.size();
            const bool has_col = inputs[0].mesh->colors && inputs[0].mesh->colors->size() == sp.size();

            auto pack = [](int32_t x, int32_t y, int32_t z) -> uint64_t {
                return (static_cast<uint64_t>(x & 0x1FFFFF) << 42) |
                       (static_cast<uint64_t>(y & 0x1FFFFF) << 21) |
                       static_cast<uint64_t>(z & 0x1FFFFF);
            };
            // Cell coordinate of one axis, kept inside the 21 bits of the key (a non-finite position goes to cell 0).
            // Snapped to 1/1024 of a cell first: copies of a vertex that only differ by rounding share their cell.
            auto cell_of = [inv](float v) -> int32_t {
                const float f = std::floor(std::round(v * inv * 1024.0f) / 1024.0f);
                if (!std::isfinite(f)) return 0;
                return static_cast<int32_t>(std::clamp(f, -1048576.0f, 1048575.0f));
            };

            // 1. One position per occupied cell: the mean of its vertices.
            std::unordered_map<uint64_t, uint32_t> cell_ids;
            std::vector<uint32_t> remap(sp.size(), 0);
            std::vector<Vec3f> cell_pos;
            std::vector<uint32_t> cell_count;
            for (std::size_t i = 0; i < sp.size(); ++i) {
                const uint64_t k = pack(cell_of(sp[i].x), cell_of(sp[i].y), cell_of(sp[i].z));
                const auto ins = cell_ids.try_emplace(k, static_cast<uint32_t>(cell_pos.size()));
                if (ins.second) { cell_pos.push_back({0, 0, 0}); cell_count.push_back(0u); }
                const uint32_t c = ins.first->second;
                cell_pos[c] = cell_pos[c] + sp[i];
                ++cell_count[c];
                remap[i] = c;
            }
            for (std::size_t c = 0; c < cell_pos.size(); ++c) cell_pos[c] = cell_pos[c] * (1.0f / static_cast<float>(cell_count[c]));

            // 2. Surviving triangles: one per set of three cells and per side. Opposite sides that are equally present
            //    are the two faces of a collapsed wall and both stay; otherwise the rarer side is a fold of the
            //    surface over itself, and keeping it would leave open edges around it.
            struct TriKey {
                uint32_t a, b, c;
                bool operator==(const TriKey& o) const { return a == o.a && b == o.b && c == o.c; }
            };
            struct TriKeyHash {
                std::size_t operator()(const TriKey& k) const {
                    return static_cast<std::size_t>((static_cast<uint64_t>(hash_u32(k.a) ^ k.b) << 32) | hash_u32(k.c ^ (k.b * 2654435761u)));
                }
            };
            struct Side {
                int balance = 0; // Triangles on the front side minus those on the back side
                bool emitted[2] = {false, false};
            };
            std::unordered_map<TriKey, Side, TriKeyHash> sides;
            const auto sorted_key = [](uint32_t a, uint32_t b, uint32_t c, bool& back) {
                back = false;
                if (a > b) { std::swap(a, b); back = !back; }
                if (b > c) { std::swap(b, c); back = !back; }
                if (a > b) { std::swap(a, b); back = !back; }
                return TriKey{a, b, c};
            };
            for (std::size_t t = 0; t + 2 < si.size(); t += 3) {
                if (si[t] >= sp.size() || si[t + 1] >= sp.size() || si[t + 2] >= sp.size()) continue;
                const uint32_t a = remap[si[t]], b = remap[si[t + 1]], c = remap[si[t + 2]];
                if (a == b || b == c || a == c) continue;
                bool back = false;
                Side& side = sides[sorted_key(a, b, c, back)];
                side.balance += back ? -1 : 1;
            }
            // 3. Output vertices: a cell is split where the faces around it diverge by more than 60 degrees, so a
            //    normal never averages the two sides of a wall. Attributes are averaged inside each group.
            struct Group {
                uint32_t cell = 0;
                uint32_t next = UINT32_MAX; // Next group of the same cell
                Vec3f ref{0, 1, 0};
                Vec3f nrm{0, 0, 0};
                Vec3f col{0, 0, 0};
                Vec2f uv{0, 0};
                float count = 0.0f;
            };
            std::vector<Group> groups;
            std::vector<uint32_t> first_group(cell_pos.size(), UINT32_MAX);
            auto oi = std::make_shared<std::vector<uint32_t>>();
            oi->reserve(si.size());
            for (std::size_t t = 0; t + 2 < si.size(); t += 3) {
                if (si[t] >= sp.size() || si[t + 1] >= sp.size() || si[t + 2] >= sp.size()) continue;
                const uint32_t a = remap[si[t]], b = remap[si[t + 1]], c = remap[si[t + 2]];
                if (a == b || b == c || a == c) continue;
                const Vec3f fn = cross3(cell_pos[b] - cell_pos[a], cell_pos[c] - cell_pos[a]);
                const float twice_area = len3(fn);
                if (!(twice_area > cell * cell * 1e-6f)) continue; // The three cells ended up on one line
                bool back = false;
                Side& side = sides[sorted_key(a, b, c, back)];
                if (side.emitted[back ? 1 : 0] || (back ? side.balance > 0 : side.balance < 0)) continue;
                side.emitted[back ? 1 : 0] = true;
                const Vec3f dir = fn * (1.0f / twice_area);
                const uint32_t corner_cell[3] = {a, b, c};
                for (std::size_t k = 0; k < 3; ++k) {
                    uint32_t* link = &first_group[corner_cell[k]];
                    while (*link != UINT32_MAX && dot3(groups[*link].ref, dir) < 0.5f) link = &groups[*link].next;
                    uint32_t id = *link;
                    if (id == UINT32_MAX) {
                        id = static_cast<uint32_t>(groups.size());
                        *link = id; // Before the push_back: `link` may point into `groups`
                        Group g;
                        g.cell = corner_cell[k];
                        g.ref = dir;
                        groups.push_back(g);
                    }
                    Group& g = groups[id];
                    const uint32_t v = si[t + k];
                    g.nrm = g.nrm + fn;
                    if (has_uv) { g.uv.x += (*inputs[0].mesh->uvs)[v].x; g.uv.y += (*inputs[0].mesh->uvs)[v].y; }
                    if (has_col) g.col = g.col + (*inputs[0].mesh->colors)[v];
                    g.count += 1.0f;
                    oi->push_back(id);
                }
            }
            if (oi->empty() && !si.empty()) {
                // Every vertex fell into the same few cells: a mesh smaller than a cell stays as it is.
                res.output = inputs[0];
                res.output.metadata["decimate_kept_input"] = "cell_size_m is larger than the mesh";
                res.ok = true;
                return res;
            }
            auto op = std::make_shared<std::vector<Vec3f>>(groups.size());
            auto on = std::make_shared<std::vector<Vec3f>>(groups.size());
            auto ouv = std::make_shared<std::vector<Vec2f>>(groups.size());
            auto ocol = std::make_shared<std::vector<Vec3f>>(has_col ? groups.size() : 0u);
            for (std::size_t i = 0; i < groups.size(); ++i) {
                const Group& g = groups[i];
                const float ic = 1.0f / g.count;
                (*op)[i] = cell_pos[g.cell];
                (*on)[i] = normalize(g.nrm);
                (*ouv)[i] = {g.uv.x * ic, g.uv.y * ic};
                if (has_col) (*ocol)[i] = g.col * ic;
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = op; m->normals = on; m->uvs = ouv; m->indices = oi;
            if (has_col) m->colors = ocol;
            m->material_name = inputs[0].mesh->material_name + "_LOD";
            m->residency = BufferResidency::CpuOnly;
            res.output = inputs[0];
            res.output.metadata["lod_input_tris"] = std::to_string(inputs[0].mesh->triangle_count());
            res.output.metadata["lod_output_tris"] = std::to_string(m->triangle_count());
            res.output.mesh = std::move(m);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 7. curve.catenary (Hanging overhead power cables / street wires between streetlamps or road nodes!)
    reg.register_op({
        "curve.catenary",
        "Curves",
        "Generates hanging catenary wire curves (power lines / garlands) connecting city streetlamps or road poles. The output CurveNetwork holds only the wires by default, replacing the input network (so curve.sweep meshes just the cables; catenary_replaced_input_edges records how many edges were dropped); set keep_input_curves to append the wires to the input network instead.",
        1,
        1,
        {
            {"pole_height_m", "Pole Attachment Height (m)", "Cable attachment height above ground", 6.5},
            {"sag_m", "Catenary Sag (m)", "Mid-span gravity sag in meters", 0.85},
            {"segments", "Segments / Span", "Subdivisions per hanging wire span", int64_t{10}},
            {"max_span_m", "Max Span Length (m)", "Maximum distance between connected poles", 45.0},
            {"keep_input_curves", "Keep Input Curves", "Append the wires to the input CurveNetwork (roads...) instead of replacing it. Downstream nodes then see the wires as extra 0.08 m wide edges", false},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty()) {
                res.error = "curve.catenary requires CityLayout or CurveNetwork on input 0";
                return res;
            }
            const float pole_h = static_cast<float>(param_f64(node, "pole_height_m", 6.5));
            const float sag = static_cast<float>(param_f64(node, "sag_m", 0.85));
            const uint32_t segs = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "segments", 10), 3, 64));
            const float max_span = static_cast<float>(std::max(2.0, param_f64(node, "max_span_m", 45.0)));
            const bool keep_input = param_bool(node, "keep_input_curves", false);

            std::vector<Vec3f> anchors;
            if (inputs[0].city && !inputs[0].city->street_props.empty()) {
                for (const auto& sp : inputs[0].city->street_props) {
                    if (sp.kind == "streetlamp") {
                        anchors.push_back({sp.world_pos.x, sp.world_pos.y + pole_h, sp.world_pos.z});
                    }
                }
            }
            if (anchors.size() < 2 && inputs[0].curves && !inputs[0].curves->nodes.empty()) {
                for (const auto& cn : inputs[0].curves->nodes) {
                    anchors.push_back({cn.position.x, cn.position.y + pole_h, cn.position.z});
                }
            }
            if (anchors.size() < 2) {
                res.error = "curve.catenary found fewer than 2 anchor poles";
                return res;
            }

            // Wires either replace the input network or are appended after it, with node and edge ids that
            // continue after the largest id already in use.
            const std::size_t input_edges = inputs[0].curves ? inputs[0].curves->edges.size() : 0u;
            auto wires = std::make_shared<CurveNetwork>();
            uint32_t node_id0 = 0;
            uint32_t eid = 0;
            if (keep_input && inputs[0].curves) {
                *wires = *inputs[0].curves;
                for (const auto& cn : wires->nodes) node_id0 = std::max(node_id0, cn.id + 1u);
                for (const auto& ce : wires->edges) eid = std::max(eid, ce.id + 1u);
            }
            const std::size_t node_slot0 = wires->nodes.size();
            const std::size_t first_wire_edge = wires->edges.size();
            wires->nodes.reserve(node_slot0 + anchors.size());
            for (std::size_t i = 0; i < anchors.size(); ++i) {
                wires->nodes.push_back({node_id0 + static_cast<uint32_t>(i), anchors[i], {}});
            }

            // Poles bucketed by max_span cells: a partner is always in one of the 3 x 3 cells around a pole.
            const auto bucket_of = [max_span](float v) {
                return static_cast<int64_t>(std::floor(std::clamp(static_cast<double>(v) / max_span, -1.0e9, 1.0e9)));
            };
            const auto bucket_key = [](int64_t bx, int64_t bz) {
                return (static_cast<uint64_t>(static_cast<uint32_t>(bx)) << 32) | static_cast<uint32_t>(bz);
            };
            std::unordered_map<uint64_t, std::vector<uint32_t>> buckets;
            for (std::size_t i = 0; i < anchors.size(); ++i) {
                if (!std::isfinite(anchors[i].x) || !std::isfinite(anchors[i].z)) continue;
                buckets[bucket_key(bucket_of(anchors[i].x), bucket_of(anchors[i].z))].push_back(static_cast<uint32_t>(i));
            }
            for (std::size_t i = 0; i < anchors.size(); ++i) {
                if (!std::isfinite(anchors[i].x) || !std::isfinite(anchors[i].z)) continue;
                std::size_t best_j = SIZE_MAX;
                float best_d2 = max_span * max_span;
                for (int64_t oz = -1; oz <= 1; ++oz) {
                    for (int64_t ox = -1; ox <= 1; ++ox) {
                        const auto bucket = buckets.find(bucket_key(bucket_of(anchors[i].x) + ox, bucket_of(anchors[i].z) + oz));
                        if (bucket == buckets.end()) continue;
                        for (const uint32_t j : bucket->second) {
                            if (j <= i) continue;
                            const Vec3f d = anchors[j] - anchors[i];
                            const float d2 = d.x * d.x + d.y * d.y + d.z * d.z;
                            if (d2 > 4.0f && (d2 < best_d2 || (d2 == best_d2 && j < best_j && best_j != SIZE_MAX))) {
                                best_d2 = d2;
                                best_j = j;
                            }
                        }
                    }
                }
                if (best_j == SIZE_MAX) continue;
                CurveEdge e;
                e.id = eid++;
                e.start_node = node_id0 + static_cast<uint32_t>(i);
                e.end_node = node_id0 + static_cast<uint32_t>(best_j);
                e.width = 0.08f;
                e.sidewalk_width = 0.0f;
                e.lanes = 0;
                e.speed_limit_kmh = 0.0f;
                e.samples.reserve(segs + 1);
                const Vec3f& a = anchors[i];
                const Vec3f& b = anchors[best_j];
                for (uint32_t s = 0; s <= segs; ++s) {
                    const float t = static_cast<float>(s) / static_cast<float>(segs);
                    Vec3f pt = a + (b - a) * t;
                    // Parabolic / hyperbolic catenary droop (0 at endpoints, -sag at t=0.5)
                    const float u = 2.0f * t - 1.0f;
                    const float droop = sag * (std::cosh(u) - std::cosh(1.0f)) / (1.0f - std::cosh(1.0f));
                    pt.y -= droop;
                    e.samples.push_back(pt);
                }
                wires->nodes[node_slot0 + i].incident_edges.push_back(e.id);
                wires->nodes[node_slot0 + best_j].incident_edges.push_back(e.id);
                wires->edges.push_back(std::move(e));
            }

            res.output = inputs[0];
            res.output.metadata["catenary_spans"] = std::to_string(wires->edges.size() - first_wire_edge);
            res.output.metadata["catenary_kept_input_curves"] = (keep_input && inputs[0].curves) ? "true" : "false";
            res.output.metadata["catenary_replaced_input_edges"] = std::to_string(keep_input ? 0u : input_edges);
            res.output.curves = std::move(wires);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 8. curve.sweep (Sweeps a tubular/rectangular cross-section along every CurveEdge -> 3D PolyMesh!)
    reg.register_op({
        "curve.sweep",
        "Curves",
        "Sweeps a circular tube profile along a CurveNetwork to generate cables, pipes, guardrails, walls, or bridges. The section is carried without twist and mitred at the bends; U goes once around the tube and V follows its length in the same proportions; open ends are closed by flat caps.",
        1,
        1,
        {
            {"radius_m", "Tube Radius (m)", "Cross-section radius in meters", 0.12},
            {"sides", "Cross-Section Sides", "Polygon sides around profile (4=square beam, 8=tube)", int64_t{6}},
            {"cap_ends", "Cap Ends", "Close both ends of every open tube with a flat cap", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "curve.sweep requires a CurveNetwork on input 0";
                return res;
            }
            const float r = static_cast<float>(std::clamp(param_f64(node, "radius_m", 0.12), 0.01, 20.0));
            const uint32_t sides = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sides", 6), 3, 24));

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            const bool caps = param_bool(node, "cap_ends", true);
            const uint32_t row = sides + 1u; // The first corner is repeated with U = 1: no triangle spans the whole texture

            std::vector<Vec3f> path;
            for (const auto& edge : inputs[0].curves->edges) {
                path.clear();
                for (const Vec3f& q : edge.samples) {
                    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) continue;
                    if (path.empty() || len3(q - path.back()) > 1e-4f) path.push_back(q);
                }
                const bool closed = path.size() > 3u && len3(path.front() - path.back()) <= 1e-3f;
                if (path.size() < 2u) continue;
                const std::size_t ns = path.size();
                const auto base_v = static_cast<uint32_t>(p->size());

                const Vec3f first_dir = normalize(path[1] - path[0]);
                const Vec3f last_dir = normalize(path[ns - 1u] - path[ns - 2u]);
                Vec3f right = normalize(cross3(first_dir, std::abs(first_dir.y) < 0.92f ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0}));
                float along = 0.0f;
                Vec3f prev_dir = closed ? last_dir : first_dir;
                Vec3f first_right{}, first_up{}, end_right{}, end_up{};
                float closing_twist = 0.0f;
                std::vector<Vec3f> dirs(ns), rights(ns);
                for (std::size_t s = 0; s < ns; ++s) {
                    const Vec3f next_dir = s + 1u < ns ? normalize(path[s + 1u] - path[s]) : (closed ? first_dir : prev_dir);
                    const Vec3f sum = prev_dir + next_dir;
                    const Vec3f tan = len3(sum) > 1e-3f ? normalize(sum) : next_dir; // A full U-turn has no bisector
                    const Vec3f carried = right - tan * dot3(right, tan);
                    right = len3(carried) > 1e-3f ? normalize(carried)
                                                  : normalize(cross3(tan, std::abs(tan.y) < 0.92f ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0}));
                    dirs[s] = tan;
                    rights[s] = right;
                    prev_dir = next_dir;
                }
                if (closed) {
                    // The section comes back turned by some angle: spread it along the loop so both ends meet.
                    const Vec3f up0 = cross3(rights[0], dirs[0]);
                    closing_twist = std::atan2(-dot3(rights[ns - 1u], up0), dot3(rights[ns - 1u], rights[0]));
                }
                for (std::size_t s = 0; s < ns; ++s) {
                    const Vec3f& tan = dirs[s];
                    const Vec3f up = cross3(rights[s], tan);
                    if (s == 0) { first_right = rights[s]; first_up = up; }
                    if (s + 1u == ns) { end_right = rights[s]; end_up = up; }
                    if (s > 0) along += len3(path[s] - path[s - 1u]);
                    // Mitre: the section lies in the bisector plane, stretched across the bend to keep the tube thickness.
                    const Vec3f seg = s + 1u < ns ? normalize(path[s + 1u] - path[s]) : last_dir;
                    const float cos_half = std::clamp(dot3(seg, tan), 0.4f, 1.0f);
                    Vec3f bend = seg - tan * dot3(seg, tan);
                    const float bend_len = len3(bend);
                    bend = bend_len > 1e-4f ? bend * (1.0f / bend_len) : Vec3f{0, 0, 0};
                    const float turn = closing_twist * static_cast<float>(s) / static_cast<float>(ns - 1u);
                    for (uint32_t k = 0; k <= sides; ++k) {
                        const float a = static_cast<float>(k % sides) * kTwoPi / static_cast<float>(sides) + turn;
                        const Vec3f radial = rights[s] * std::cos(a) + up * std::sin(a);
                        const Vec3f stretched = radial + bend * (dot3(radial, bend) * (1.0f / cos_half - 1.0f));
                        p->push_back(path[s] + stretched * r);
                        n->push_back(radial);
                        uv->push_back({static_cast<float>(k) / static_cast<float>(sides), along / (kTwoPi * r)});
                    }
                }
                for (std::size_t s = 0; s + 1u < ns; ++s) {
                    for (uint32_t k = 0; k < sides; ++k) {
                        const uint32_t r0 = base_v + static_cast<uint32_t>(s) * row + k;
                        const uint32_t r1 = r0 + row;
                        idx->push_back(r0); idx->push_back(r1); idx->push_back(r1 + 1u);
                        idx->push_back(r0); idx->push_back(r1 + 1u); idx->push_back(r0 + 1u);
                    }
                }
                if (!caps || closed) continue;
                for (int end = 0; end < 2; ++end) {
                    const std::size_t s = end == 0 ? 0u : ns - 1u;
                    const Vec3f out = end == 0 ? first_dir * -1.0f : last_dir;
                    const Vec3f& cr = end == 0 ? first_right : end_right;
                    const Vec3f& cu = end == 0 ? first_up : end_up;
                    const auto cb = static_cast<uint32_t>(p->size());
                    for (uint32_t k = 0; k < sides; ++k) {
                        const float a = static_cast<float>(k) * kTwoPi / static_cast<float>(sides);
                        p->push_back(path[s] + (cr * std::cos(a) + cu * std::sin(a)) * r);
                        n->push_back(out);
                        uv->push_back({0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a)});
                    }
                    for (uint32_t k = 1; k + 1u < sides; ++k) {
                        idx->push_back(cb);
                        idx->push_back(end == 0 ? cb + k : cb + k + 1u);
                        idx->push_back(end == 0 ? cb + k + 1u : cb + k);
                    }
                }
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            m->material_name = "SeedxelSweptCurve";
            m->residency = BufferResidency::CpuOnly;
            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 9. geo.copy_to_points (Houdini's iconic Copy-to-Points SOP!)
    reg.register_op({
        "geo.copy_to_points",
        "Geometry",
        "Copies the PolyMesh on input 0 onto the first max_copies points of the PointCloud on input 1, respecting @P, @pscale, and deterministic yaw. Fails when the copies would exceed max_total_vertices; points with a zero or non-finite scale or position are skipped (copy_to_points_skipped).",
        2,
        1,
        {
            {"max_copies", "Max Copies", "Safety cap on merged mesh copies", int64_t{500}},
            {"seed", "Random Yaw Seed", "Deterministic orientation variation seed", int64_t{101}},
            {"max_total_vertices", "Max Total Vertices", "Vertex budget of the merged mesh (copies x prototype vertices); the node fails with an explicit error beyond it", int64_t{8000000}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.size() < 2 || !inputs[0].mesh || !inputs[1].points || inputs[1].points->count() == 0) {
                res.error = "geo.copy_to_points requires a PolyMesh on input 0 and a PointCloud on input 1";
                return res;
            }
            // Resolve the triangle list once (an un-indexed prototype is a triangle list), not once per copy.
            PolyMesh proto = *inputs[0].mesh;
            proto.indices = resolve_triangle_indices(proto);
            const auto& pts = *inputs[1].points;
            const std::size_t cap = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_copies", 500), 1, 20000));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 101));
            const std::size_t ncopy = std::min(cap, pts.count());
            const uint64_t budget = static_cast<uint64_t>(
                std::clamp<int64_t>(param_i64(node, "max_total_vertices", 8000000), 3, 0xFFFFFFFFll));

            const uint64_t proto_verts = proto.vertex_count();
            if (proto_verts == 0) {
                res.error = "geo.copy_to_points: the PolyMesh on input 0 has no vertices";
                return res;
            }
            const uint64_t total_verts = proto_verts * static_cast<uint64_t>(ncopy);
            if (total_verts > budget) {
                res.error = "geo.copy_to_points: " + std::to_string(ncopy) + " copies of a " + std::to_string(proto_verts) +
                            "-vertex mesh need " + std::to_string(total_verts) + " vertices, above max_total_vertices (" +
                            std::to_string(budget) + "); lower max_copies, simplify the mesh (mesh.decimate_lod) or raise the budget";
                return res;
            }

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto col = std::make_shared<std::vector<Vec3f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            p->reserve(static_cast<std::size_t>(total_verts));
            n->reserve(static_cast<std::size_t>(total_verts));
            uv->reserve(static_cast<std::size_t>(total_verts));
            idx->reserve(proto.indices->size() * ncopy);
            std::size_t copied = 0, skipped = 0;
            for (std::size_t i = 0; i < ncopy; ++i) {
                const float sc = (pts.pscale && i < pts.pscale->size()) ? (*pts.pscale)[i] : 1.0f;
                const Vec3f& at = (*pts.positions)[i];
                const float yaw = hash_unit_f32(seed, static_cast<uint32_t>(i), 7u) * kTwoPi;
                const bool placed = std::isfinite(at.x) && std::isfinite(at.y) && std::isfinite(at.z) &&
                                    append_mesh(*p, *n, *uv, *idx, proto, at, yaw, {sc, sc, sc}, col.get());
                if (placed) ++copied; else ++skipped;
            }
            if (copied == 0) {
                res.error = "geo.copy_to_points: every point has a zero or non-finite scale or position";
                return res;
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            if (!col->empty()) m->colors = col;
            m->material_name = proto.material_name + "_Copies";
            m->residency = BufferResidency::CpuOnly;
            res.output = inputs[1];
            res.output.metadata["copy_to_points_count"] = std::to_string(copied);
            res.output.metadata["copy_to_points_skipped"] = std::to_string(skipped);
            res.output.metadata["copy_to_points_vertices"] = std::to_string(p->size());
            res.output.mesh = std::move(m);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 10. geo.for_each_building (Per-building CGA architectural detail pass: pitched roofs, chimneys, balconies!)
    reg.register_op({
        "geo.for_each_building",
        "City",
        "For-Each procedural architectural grammar pass over every building: generates pitched/gabled roofs, chimneys, and street-facing balconies. Follows the real outline: one gable per wing, a hipped roof on convex polygons, nothing on other polygons. Downtown buildings keep flat roofs.",
        1,
        1,
        {
            {"roof_pitch_m", "Roof Peak Height (m)", "Gable roof ridge height for residential/commercial buildings", 3.2},
            {"add_balconies", "Add Balconies", "Generate upper-floor balconies on street facades", true},
            {"add_chimneys", "Add Chimneys", "Generate rooftop chimneys & HVAC units", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "geo.for_each_building requires a CityLayout on input 0";
                return res;
            }
            const float peak_h = static_cast<float>(std::clamp(param_f64(node, "roof_pitch_m", 3.2), 0.5, 10.0));
            const bool do_balc = param_bool(node, "add_balconies", true);
            const bool do_chim = param_bool(node, "add_chimneys", true);

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            std::size_t pitched_roofs = 0, balconies = 0, chimneys = 0;

            auto add_tri = [&](const Vec3f& a, const Vec3f& b, const Vec3f& c) {
                const Vec3f fn = normalize(cross3(b - a, c - a));
                const uint32_t base = static_cast<uint32_t>(p->size());
                p->push_back(a); p->push_back(b); p->push_back(c);
                n->push_back(fn); n->push_back(fn); n->push_back(fn);
                uv->push_back({0, 0}); uv->push_back({1, 0}); uv->push_back({0.5f, 1});
                idx->push_back(base); idx->push_back(base + 1); idx->push_back(base + 2);
            };

            auto balc_box = make_box_mesh(2.6f, 0.25f, 1.1f);
            auto chim_box = make_box_mesh(0.9f, 2.2f, 0.9f);

            for (const auto& b : inputs[0].city->buildings) {
                if (b.is_destroyed) continue;
                const auto tiers = building_tiers(b);
                if (tiers.empty()) continue;
                const BuildingTier& top = tiers.back();
                const float h = static_cast<float>(top.first_floor + top.floor_count) * b.floor_height_m;
                const bool gabled = b.zone != BuildingZone::Downtown;
                constexpr float kEaves = 0.35f;
                Vec3f anchor{0.0f, 0.0f, 0.0f}; // Under the roof ridge, where the chimney stands
                float roof_at_anchor = 0.0f;

                if (!top.parts.empty()) {
                    // One gable per wing, its ridge along the longer side.
                    for (std::size_t i = 0; i < top.parts.size(); ++i) {
                        const LocalRect& r = top.parts[i];
                        const float x0 = r.min_x - kEaves, x1 = r.max_x + kEaves, z0 = r.min_z - kEaves, z1 = r.max_z + kEaves;
                        const float cx = (x0 + x1) * 0.5f, cz = (z0 + z1) * 0.5f;
                        const bool along_x = x1 - x0 >= z1 - z0;
                        if (i == 0) {
                            anchor = along_x ? Vec3f{cx + (x1 - x0) * 0.22f, 0.0f, cz - (z1 - z0) * 0.12f} : Vec3f{cx - (x1 - x0) * 0.12f, 0.0f, cz + (z1 - z0) * 0.22f};
                            roof_at_anchor = gabled ? peak_h * 0.76f : 0.0f;
                        }
                        if (!gabled) continue;
                        const auto at = [&](float x, float y, float z) { return b.local_to_world({x, h + y, z}); };
                        const Vec3f fl = at(x0, 0, z1), fr = at(x1, 0, z1), bl = at(x0, 0, z0), br = at(x1, 0, z0);
                        if (along_x) {
                            const Vec3f rl = at(x0, peak_h, cz), rr = at(x1, peak_h, cz);
                            add_tri(fl, fr, rr); add_tri(fl, rr, rl);
                            add_tri(br, bl, rl); add_tri(br, rl, rr);
                            add_tri(bl, fl, rl); add_tri(fr, br, rr);
                        } else {
                            const Vec3f rf = at(cx, peak_h, z1), rb = at(cx, peak_h, z0);
                            add_tri(fr, br, rb); add_tri(fr, rb, rf);
                            add_tri(bl, fl, rf); add_tri(bl, rf, rb);
                            add_tri(fl, fr, rf); add_tri(br, bl, rb);
                        }
                    }
                    if (gabled) ++pitched_roofs;
                } else {
                    for (const Vec3f& c : top.outline) anchor = anchor + c * (1.0f / static_cast<float>(top.outline.size()));
                    const auto eaves = offset_polygon_xz(top.outline, -kEaves);
                    if (gabled && is_convex_xz(top.outline) && eaves.size() >= 3u) {
                        // Hipped roof up to one point. A concave outline keeps the roof of the building.
                        const Vec3f tip = b.local_to_world({anchor.x, h + peak_h, anchor.z});
                        for (std::size_t i = 0; i < eaves.size(); ++i) {
                            const Vec3f& c = eaves[i];
                            const Vec3f& d = eaves[(i + 1u) % eaves.size()];
                            add_tri(b.local_to_world({d.x, h, d.z}), b.local_to_world({c.x, h, c.z}), tip);
                        }
                        roof_at_anchor = peak_h;
                        ++pitched_roofs;
                    } else if (!point_in_poly_xz(anchor.x, anchor.z, top.outline)) {
                        continue;
                    }
                }
                if (do_chim) {
                    append_mesh(*p, *n, *uv, *idx, *chim_box, b.local_to_world({anchor.x, h + roof_at_anchor + (gabled ? 0.0f : 1.1f), anchor.z}), b.yaw_rad);
                    ++chimneys;
                }
                if (do_balc) {
                    for (const BuildingTier& tier : tiers) {
                        // The longest wall that faces the street (local +Z)
                        Vec3f mid{0, 0, 0}, out{0, 0, 0};
                        float best = 2.8f;
                        for (std::size_t i = 0; i < tier.outline.size(); ++i) {
                            const Vec3f& c = tier.outline[i];
                            const Vec3f& d = tier.outline[(i + 1u) % tier.outline.size()];
                            const float len = std::hypot(d.x - c.x, d.z - c.z);
                            if (len < 1e-3f) continue;
                            const Vec3f normal{(d.z - c.z) / len, 0.0f, -(d.x - c.x) / len};
                            if (normal.z > 0.7f && len * normal.z > best) { best = len * normal.z; mid = (c + d) * 0.5f; out = normal; }
                        }
                        if (out.z <= 0.0f) continue;
                        for (uint32_t f = std::max(1u, tier.first_floor); f < tier.first_floor + tier.floor_count; ++f) {
                            const Vec3f at = mid + out * 0.55f;
                            append_mesh(*p, *n, *uv, *idx, *balc_box, b.local_to_world({at.x, static_cast<float>(f) * b.floor_height_m, at.z}), b.yaw_rad - std::atan2(out.x, out.z));
                            ++balconies;
                        }
                    }
                }
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            m->material_name = "SeedxelCGAArchDetails";
            m->residency = BufferResidency::CpuOnly;

            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.output.metadata["cga_pitched_roofs"] = std::to_string(pitched_roofs);
            res.output.metadata["cga_balconies"] = std::to_string(balconies);
            res.output.metadata["cga_chimneys"] = std::to_string(chimneys);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 10. foliage.generate_tree_mesh (species-aware multi-LOD tree, dead tree or stump)
    reg.register_op({
        "foliage.generate_tree_mesh",
        "Geometry",
        "Generates a multi-LOD 3D procedural tree PolyMesh with vertex colors: curved tapered trunk with root flare, recursive branches and leaf sprays by species, a dead tree, or a stump one tenth of height_m tall. The tree is exactly height_m tall and its crown exactly crown_radius_m wide at every LOD (ready for .glb / UE5 Nanite).",
        0,
        1,
        {
            {"species", "Species", "Tree archetype: oak, pine, autumn_maple, cypress, birch, or bush", std::string("oak")},
            {"height_m", "Height (m)", "Total tree height in meters", 11.5},
            {"crown_radius_m", "Crown Radius (m)", "Horizontal foliage crown radius", 4.6},
            {"lod", "LOD Level", "0=High (Nanite), 1=Medium, 2=Low, 3=Far (see lod3_shape)", int64_t{0}},
            {"lod3_shape", "LOD 3 Shape", "billboard = two crossed cards to texture with an impostor, volume = untextured low-poly tree (under 300 triangles)", std::string("billboard")},
            {"seed", "Seed", "Deterministic RNG seed", int64_t{4242}},
            {"state", "State", "alive, dead (bare broken branches), or stump (cut trunk only)", std::string("alive")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            TreeMeshParams tp;
            tp.species = param_str(node, "species", "oak");
            static constexpr const char* kSpecies[] = {"oak", "pine", "autumn_maple", "cypress", "birch", "bush"};
            if (std::none_of(std::begin(kSpecies), std::end(kSpecies), [&](const char* s) { return tp.species == s; })) {
                res.error = "foliage.generate_tree_mesh: unknown species '" + tp.species + "' (oak, pine, autumn_maple, cypress, birch, bush)";
                return res;
            }
            const std::string state = param_str(node, "state", "alive");
            if (state != "alive" && state != "dead" && state != "stump") {
                res.error = "foliage.generate_tree_mesh: unknown state '" + state + "' (alive, dead, stump)";
                return res;
            }
            tp.dead = state == "dead";
            tp.stump = state == "stump";
            tp.height_m = static_cast<float>(std::clamp(param_f64(node, "height_m", 11.5), tp.species == "bush" ? 0.3 : 3.0, 45.0));
            tp.crown_radius_m = static_cast<float>(std::clamp(param_f64(node, "crown_radius_m", 4.6), tp.species == "bush" ? 0.2 : 1.0, 20.0));
            tp.seed = static_cast<uint32_t>(param_i64(node, "seed", 4242));
            const int lod = static_cast<int>(std::clamp<int64_t>(param_i64(node, "lod", 0), 0, 3));
            tp.lod = static_cast<uint32_t>(lod);

            const std::string far_shape = param_str(node, "lod3_shape", "billboard");
            if (far_shape != "billboard" && far_shape != "volume") {
                res.error = "foliage.generate_tree_mesh: unknown lod3_shape '" + far_shape + "' (billboard, volume)";
                return res;
            }

            std::shared_ptr<PolyMesh> m;
            if (lod >= 3 && state == "alive" && far_shape == "billboard") {
                // Two crossed vertical cards spanning the tree.
                auto p = std::make_shared<std::vector<Vec3f>>();
                auto n = std::make_shared<std::vector<Vec3f>>();
                auto uv = std::make_shared<std::vector<Vec2f>>();
                auto idx = std::make_shared<std::vector<uint32_t>>();
                for (const Vec3f& ax : {Vec3f{1, 0, 0}, Vec3f{0, 0, 1}}) {
                    const auto vb = static_cast<uint32_t>(p->size());
                    const Vec3f half = ax * tp.crown_radius_m, up{0, tp.height_m, 0};
                    const Vec3f nn = cross3(ax, {0, 1, 0});
                    p->push_back(half * -1.0f); p->push_back(half); p->push_back(half + up); p->push_back(up - half);
                    for (int k = 0; k < 4; ++k) n->push_back(nn);
                    uv->push_back({0, 0}); uv->push_back({1, 0}); uv->push_back({1, 1}); uv->push_back({0, 1});
                    for (const uint32_t k : {0u, 1u, 2u, 0u, 2u, 3u}) idx->push_back(vb + k);
                }
                m = std::make_shared<PolyMesh>();
                m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            } else {
                m = std::make_shared<PolyMesh>(*build_tree_mesh(tp));
            }
            m->material_name = "SeedxelTree_" + tp.species + "_LOD" + std::to_string(lod);
            m->residency = BufferResidency::CpuOnly;

            res.output.mesh = std::move(m);
            res.output.metadata["tree_species"] = tp.species;
            res.output.metadata["tree_lod"] = std::to_string(lod);
            res.output.metadata["tree_triangles"] = std::to_string(res.output.mesh->triangle_count());
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 11. mat.generate_pbr_textures (Shaderixel / UE5 / GLB Procedural PBR Albedo + Tangent-Space Normal Generator!)
    reg.register_op({
        "mat.generate_pbr_textures",
        "Materials",
        "Synthesizes tileable procedural PBR Albedo & Tangent-Space Normal PNG textures (asphalt, masonry, glass, roof, concrete) for Shaderixel, UE5, and GLB.",
        0,
        1,
        {
            {"preset", "Material Preset", "asphalt, masonry, glass, roof, or concrete", std::string("masonry")},
            {"resolution", "Resolution", "Square texture resolution (64..1024)", int64_t{256}},
            {"output_dir", "Output Directory", "Destination folder for albedo & normal PNG files", std::string("seedxel_pbr_textures")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            const std::string preset = param_str(node, "preset", "masonry");
            const uint32_t sz = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "resolution", 256), 32, 1024));
            // The preset names the output files: only the known ones are accepted, never a path.
            static constexpr const char* kPresets[] = {"asphalt", "masonry", "glass", "roof", "concrete"};
            if (std::none_of(std::begin(kPresets), std::end(kPresets), [&](const char* s) { return preset == s; })) {
                res.error = "mat.generate_pbr_textures: unknown preset '" + preset + "' (asphalt, masonry, glass, roof, concrete)";
                return res;
            }
            const std::filesystem::path dir = path_from_utf8(param_str(node, "output_dir", "seedxel_pbr_textures"));

            std::vector<uint8_t> alb_png, nrm_png;
            if (!io::synthesize_procedural_pbr_pngs(preset, sz, alb_png, nrm_png)) {
                res.error = "Failed to synthesize PBR PNG textures for preset: " + preset;
                return res;
            }
            if (!dir.empty()) {
                std::error_code ec, ec_check;
                std::filesystem::create_directories(dir, ec);
                if (ec && !std::filesystem::is_directory(dir, ec_check)) {
                    res.error = "mat.generate_pbr_textures: cannot create output directory '" + path_to_utf8(dir) + "': " + ec.message();
                    return res;
                }
            }
            const auto alb_p = dir / (preset + "_albedo.png");
            const auto nrm_p = dir / (preset + "_normal.png");
            auto write_png = [](const std::filesystem::path& path, const std::vector<uint8_t>& bytes) -> bool {
                std::ofstream f(path, std::ios::binary | std::ios::trunc);
                if (!f) return false;
                f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                f.flush();
                return f.good();
            };
            if (!write_png(alb_p, alb_png)) {
                res.error = "mat.generate_pbr_textures: cannot write '" + path_to_utf8(alb_p) + "'";
                return res;
            }
            if (!write_png(nrm_p, nrm_png)) {
                res.error = "mat.generate_pbr_textures: cannot write '" + path_to_utf8(nrm_p) + "'";
                return res;
            }
            res.written_files = {path_to_utf8(alb_p), path_to_utf8(nrm_p)};
            if (!inputs.empty()) res.output = inputs[0];
            res.output.metadata["pbr_preset"] = preset;
            res.output.metadata["pbr_albedo_png"] = path_to_utf8(alb_p);
            res.output.metadata["pbr_normal_png"] = path_to_utf8(nrm_p);
            res.output.metadata["pbr_bytes"] = std::to_string(alb_png.size() + nrm_png.size());
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
