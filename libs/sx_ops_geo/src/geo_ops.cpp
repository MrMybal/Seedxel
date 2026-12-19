#include "sx/ops/geo_ops.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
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
            } else {
                res.output.mesh = make_box_mesh(sx, sy, sz);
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
        "Generates distortion-free triplanar box-projected UVs in world-space meters.",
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
            const auto& sp = *inputs[0].mesh->positions;
            const bool has_n = inputs[0].mesh->normals && inputs[0].mesh->normals->size() == sp.size();
            auto uvs = std::make_shared<std::vector<Vec2f>>(sp.size());
            for (std::size_t i = 0; i < sp.size(); ++i) {
                const Vec3f n = has_n ? (*inputs[0].mesh->normals)[i] : Vec3f{0, 1, 0};
                const float ax = std::abs(n.x), ay = std::abs(n.y), az = std::abs(n.z);
                if (ay >= ax && ay >= az) (*uvs)[i] = {sp[i].x * inv, sp[i].z * inv};
                else if (ax >= az) (*uvs)[i] = {sp[i].z * inv, sp[i].y * inv};
                else (*uvs)[i] = {sp[i].x * inv, sp[i].y * inv};
            }
            auto m = std::make_shared<PolyMesh>(*inputs[0].mesh);
            m->uvs = std::move(uvs);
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
        "Decimates a PolyMesh via spatial voxel vertex clustering to generate clean game LODs (LOD1/LOD2/LOD3).",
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
            const bool has_n = inputs[0].mesh->normals && inputs[0].mesh->normals->size() == sp.size();
            const bool has_uv = inputs[0].mesh->uvs && inputs[0].mesh->uvs->size() == sp.size();
            const bool has_col = inputs[0].mesh->colors && inputs[0].mesh->colors->size() == sp.size();

            struct Cluster {
                Vec3f pos{0, 0, 0};
                Vec3f nrm{0, 0, 0};
                Vec3f col{0, 0, 0};
                Vec2f uv{0, 0};
                uint32_t count = 0;
                uint32_t out_id = 0;
            };
            std::unordered_map<uint64_t, Cluster> map;
            std::vector<uint32_t> remap(sp.size(), 0);
            auto pack = [](int32_t x, int32_t y, int32_t z) -> uint64_t {
                return (static_cast<uint64_t>(x & 0x1FFFFF) << 42) |
                       (static_cast<uint64_t>(y & 0x1FFFFF) << 21) |
                       static_cast<uint64_t>(z & 0x1FFFFF);
            };

            // Cell coordinate of one axis, kept inside the 21 bits of the key (a non-finite position goes to cell 0).
            auto cell_of = [inv](float v) -> int32_t {
                const float f = std::floor(v * inv);
                if (!std::isfinite(f)) return 0;
                return static_cast<int32_t>(std::clamp(f, -1048576.0f, 1048575.0f));
            };

            uint32_t next_id = 0;
            for (std::size_t i = 0; i < sp.size(); ++i) {
                const uint64_t k = pack(cell_of(sp[i].x), cell_of(sp[i].y), cell_of(sp[i].z));
                auto it = map.find(k);
                if (it == map.end()) {
                    Cluster c;
                    c.out_id = next_id++;
                    it = map.emplace(k, c).first;
                }
                auto& c = it->second;
                c.pos = c.pos + sp[i];
                if (has_n) c.nrm = c.nrm + (*inputs[0].mesh->normals)[i];
                if (has_uv) { c.uv.x += (*inputs[0].mesh->uvs)[i].x; c.uv.y += (*inputs[0].mesh->uvs)[i].y; }
                if (has_col) c.col = c.col + (*inputs[0].mesh->colors)[i];
                ++c.count;
                remap[i] = c.out_id;
            }

            auto op = std::make_shared<std::vector<Vec3f>>(next_id);
            auto on = std::make_shared<std::vector<Vec3f>>(next_id, Vec3f{0, 1, 0});
            auto ouv = std::make_shared<std::vector<Vec2f>>(next_id);
            auto ocol = std::make_shared<std::vector<Vec3f>>(has_col ? next_id : 0u);
            for (const auto& [_, c] : map) {
                const float ic = 1.0f / static_cast<float>(std::max(1u, c.count));
                (*op)[c.out_id] = c.pos * ic;
                (*on)[c.out_id] = has_n ? normalize(c.nrm) : Vec3f{0, 1, 0};
                (*ouv)[c.out_id] = {c.uv.x * ic, c.uv.y * ic};
                if (has_col) (*ocol)[c.out_id] = c.col * ic;
            }

            auto oi = std::make_shared<std::vector<uint32_t>>();
            oi->reserve(si.size());
            for (std::size_t t = 0; t + 2 < si.size(); t += 3) {
                if (si[t] >= sp.size() || si[t + 1] >= sp.size() || si[t + 2] >= sp.size()) continue;
                const uint32_t a = remap[si[t]], b = remap[si[t + 1]], c = remap[si[t + 2]];
                if (a != b && b != c && a != c) {
                    oi->push_back(a); oi->push_back(b); oi->push_back(c);
                }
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

            for (std::size_t i = 0; i < anchors.size(); ++i) {
                std::size_t best_j = SIZE_MAX;
                float best_d2 = max_span * max_span;
                for (std::size_t j = i + 1; j < anchors.size(); ++j) {
                    const Vec3f d = anchors[j] - anchors[i];
                    const float d2 = d.x * d.x + d.y * d.y + d.z * d.z;
                    if (d2 > 4.0f && d2 < best_d2) {
                        best_d2 = d2;
                        best_j = j;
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
        "Sweeps a circular tube profile along a CurveNetwork to generate cables, pipes, guardrails, walls, or bridges.",
        1,
        1,
        {
            {"radius_m", "Tube Radius (m)", "Cross-section radius in meters", 0.12},
            {"sides", "Cross-Section Sides", "Polygon sides around profile (4=square beam, 8=tube)", int64_t{6}},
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

            for (const auto& edge : inputs[0].curves->edges) {
                if (edge.samples.size() < 2) continue;
                const uint32_t base_v = static_cast<uint32_t>(p->size());
                const std::size_t ns = edge.samples.size();
                for (std::size_t s = 0; s < ns; ++s) {
                    const Vec3f& cur = edge.samples[s];
                    Vec3f tan = (s + 1 < ns) ? (edge.samples[s + 1] - cur) : (cur - edge.samples[s - 1]);
                    tan = normalize(tan);
                    Vec3f up = (std::abs(tan.y) < 0.92f) ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0};
                    Vec3f right = normalize(cross3(tan, up));
                    up = normalize(cross3(right, tan));

                    for (uint32_t k = 0; k < sides; ++k) {
                        const float a = static_cast<float>(k) * kTwoPi / static_cast<float>(sides);
                        const Vec3f radial = right * std::cos(a) + up * std::sin(a);
                        p->push_back(cur + radial * r);
                        n->push_back(radial);
                        uv->push_back({static_cast<float>(k) / static_cast<float>(sides), static_cast<float>(s)});
                    }
                }
                for (std::size_t s = 0; s + 1 < ns; ++s) {
                    for (uint32_t k = 0; k < sides; ++k) {
                        const uint32_t kn = (k + 1) % sides;
                        const uint32_t r0 = base_v + static_cast<uint32_t>(s) * sides;
                        const uint32_t r1 = r0 + sides;
                        idx->push_back(r0 + k); idx->push_back(r1 + k); idx->push_back(r1 + kn);
                        idx->push_back(r0 + k); idx->push_back(r1 + kn); idx->push_back(r0 + kn);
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
        "For-Each procedural architectural grammar pass over every building: generates pitched/gabled roofs, chimneys, and street-facing balconies. Works on the bounding rectangle of each building: every non-Downtown building gets a gable roof, whatever its footprint shape, footprint polygon or roof style.",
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
                const float h = static_cast<float>(b.floors) * b.floor_height_m;
                const float hw = b.width_m * 0.5f + 0.35f;
                const float hd = b.depth_m * 0.5f + 0.35f;

                // Residential & Commercial get pitched gable roofs; Downtown gets rooftop HVAC/penthouse!
                if (b.zone != BuildingZone::Downtown) {
                    const Vec3f fl = b.local_to_world({-hw, h,  hd});
                    const Vec3f fr = b.local_to_world({ hw, h,  hd});
                    const Vec3f bl = b.local_to_world({-hw, h, -hd});
                    const Vec3f br = b.local_to_world({ hw, h, -hd});
                    const Vec3f rl = b.local_to_world({-hw, h + peak_h, 0.0f});
                    const Vec3f rr = b.local_to_world({ hw, h + peak_h, 0.0f});
                    // Front & back sloped roof planes
                    add_tri(fl, fr, rr); add_tri(fl, rr, rl);
                    add_tri(br, bl, rl); add_tri(br, rl, rr);
                    // Left & right gable end triangles
                    add_tri(bl, fl, rl);
                    add_tri(fr, br, rr);
                    ++pitched_roofs;
                }
                if (do_chim) {
                    const Vec3f cpos = b.local_to_world({hw * 0.45f, h + (b.zone == BuildingZone::Downtown ? 1.1f : peak_h * 0.7f), -hd * 0.25f});
                    append_mesh(*p, *n, *uv, *idx, *chim_box, cpos, b.yaw_rad);
                    ++chimneys;
                }
                if (do_balc && b.floors >= 2) {
                    for (uint32_t f = 1; f < b.floors; ++f) {
                        const Vec3f bpos = b.local_to_world({0.0f, static_cast<float>(f) * b.floor_height_m, hd + 0.35f});
                        append_mesh(*p, *n, *uv, *idx, *balc_box, bpos, b.yaw_rad);
                        ++balconies;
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

    // 10. foliage.generate_tree_mesh (Space Colonization + Da Vinci Pipe-Model Multi-LOD Procedural Tree Generator!)
    reg.register_op({
        "foliage.generate_tree_mesh",
        "Geometry",
        "Generates a multi-LOD 3D procedural tree PolyMesh using Space Colonization branching, Da Vinci pipe-model trunk/limb tapering, root flare, and angled foliage clusters (ready for .glb / UE5 Nanite).",
        0,
        1,
        {
            {"species", "Species", "Tree archetype: oak, pine, autumn_maple, or cypress", std::string("oak")},
            {"height_m", "Height (m)", "Total tree height in meters", 11.5},
            {"crown_radius_m", "Crown Radius (m)", "Horizontal foliage crown radius", 4.6},
            {"lod", "LOD Level", "0=High (Nanite), 1=Medium, 2=Low, 3=Cross-Billboard", int64_t{0}},
            {"seed", "Seed", "Deterministic RNG seed", int64_t{4242}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const std::string species = param_str(node, "species", "oak");
            const float total_h = static_cast<float>(std::clamp(param_f64(node, "height_m", 11.5), 3.0, 45.0));
            const float crown_r = static_cast<float>(std::clamp(param_f64(node, "crown_radius_m", 4.6), 1.0, 20.0));
            const int lod = static_cast<int>(std::clamp<int64_t>(param_i64(node, "lod", 0), 0, 3));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 4242));

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            auto emit_card = [&](const Vec3f& c, const Vec3f& ax, const Vec3f& ay, float w, float h) {
                const uint32_t vb = static_cast<uint32_t>(p->size());
                Vec3f nn{ax.y * ay.z - ax.z * ay.y, ax.z * ay.x - ax.x * ay.z, ax.x * ay.y - ax.y * ay.x};
                const float nl = std::max(1e-5f, std::sqrt(nn.x * nn.x + nn.y * nn.y + nn.z * nn.z));
                nn = {nn.x / nl, nn.y / nl, nn.z / nl};
                const Vec3f hw = ax * (w * 0.5f), hh = ay * (h * 0.5f);
                p->push_back(c - hw - hh); p->push_back(c + hw - hh); p->push_back(c + hw + hh); p->push_back(c - hw + hh);
                for (int k = 0; k < 4; ++k) n->push_back(nn);
                uv->push_back({0, 0}); uv->push_back({1, 0}); uv->push_back({1, 1}); uv->push_back({0, 1});
                idx->push_back(vb); idx->push_back(vb + 1); idx->push_back(vb + 2);
                idx->push_back(vb); idx->push_back(vb + 2); idx->push_back(vb + 3);
            };

            if (lod >= 3) {
                // LOD3: Ultra-low-poly 2-plane crossed foliage billboard card!
                emit_card({0, total_h * 0.5f, 0}, {1, 0, 0}, {0, 1, 0}, crown_r * 2.0f, total_h);
                emit_card({0, total_h * 0.5f, 0}, {0, 0, 1}, {0, 1, 0}, crown_r * 2.0f, total_h);
            } else {
                const bool is_conifer = (species == "pine" || species == "cypress");
                const float trunk_base_h = total_h * (is_conifer ? 0.22f : 0.36f);
                const float crown_h = total_h - trunk_base_h;

                // 1. Seed 3D Space-Colonization crown attractors inside species-appropriate volume
                const int n_attr = (lod == 0) ? 140 : ((lod == 1) ? 72 : 34);
                struct Attractor { Vec3f pos; bool active = true; };
                std::vector<Attractor> attrs;
                attrs.reserve(static_cast<std::size_t>(n_attr));
                for (int i = 0; i < n_attr; ++i) {
                    const float u1 = hash_unit_f32(seed, static_cast<uint32_t>(i), 1u);
                    const float u2 = hash_unit_f32(seed, static_cast<uint32_t>(i), 2u);
                    const float u3 = hash_unit_f32(seed, static_cast<uint32_t>(i), 3u);
                    const float ang = u1 * 6.2831853f;
                    const float fy = u2;
                    const float env_r = is_conifer
                        ? crown_r * (1.0f - fy * 0.88f)
                        : crown_r * std::sin(std::clamp(fy, 0.05f, 0.98f) * 3.14159f);
                    const float rr = env_r * std::sqrt(u3);
                    attrs.push_back({{std::cos(ang) * rr, trunk_base_h + fy * crown_h, std::sin(ang) * rr}, true});
                }

                // 2. Grow main curved trunk + iterative Space-Colonization branches!
                struct BranchNode {
                    Vec3f pos;
                    int parent = -1;
                    float radius = 0.06f;
                    int child_count = 0;
                    Vec3f grow_dir{0, 0, 0};
                    int pull_count = 0;
                };
                std::vector<BranchNode> nodes;
                const float step_len = std::clamp(total_h * (lod == 0 ? 0.075f : 0.11f), 0.55f, 1.6f);
                const int trunk_steps = std::max(3, static_cast<int>(trunk_base_h / step_len));
                Vec3f cur{0, 0, 0};
                nodes.push_back({cur, -1, 0.1f, 0, {0, 0, 0}, 0});
                for (int s = 1; s <= trunk_steps; ++s) {
                    const float sway_x = (hash_unit_f32(seed, static_cast<uint32_t>(s), 9u) - 0.5f) * 0.16f;
                    const float sway_z = (hash_unit_f32(seed, static_cast<uint32_t>(s), 10u) - 0.5f) * 0.16f;
                    cur = {cur.x + sway_x, cur.y + step_len, cur.z + sway_z};
                    nodes.back().child_count++;
                    nodes.push_back({cur, static_cast<int>(nodes.size()) - 1, 0.08f, 0, {0, 0, 0}, 0});
                }

                const float infl_r = crown_r * 1.45f;
                const float kill_r = step_len * 1.45f;
                const int max_iters = (lod == 0) ? 26 : ((lod == 1) ? 16 : 10);
                for (int it = 0; it < max_iters && nodes.size() < 260u; ++it) {
                    for (auto& bn : nodes) { bn.grow_dir = {0, 0, 0}; bn.pull_count = 0; }
                    bool any_active = false;
                    for (auto& at : attrs) {
                        if (!at.active) continue;
                        int best_n = -1;
                        float best_d2 = infl_r * infl_r;
                        for (std::size_t ni = 0; ni < nodes.size(); ++ni) {
                            const Vec3f d = at.pos - nodes[ni].pos;
                            const float d2 = d.x * d.x + d.y * d.y + d.z * d.z;
                            if (d2 < kill_r * kill_r) { at.active = false; best_n = -1; break; }
                            if (d2 < best_d2) { best_d2 = d2; best_n = static_cast<int>(ni); }
                        }
                        if (best_n >= 0 && at.active) {
                            any_active = true;
                            const Vec3f d = at.pos - nodes[static_cast<std::size_t>(best_n)].pos;
                            const float dl = std::max(1e-4f, std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z));
                            nodes[static_cast<std::size_t>(best_n)].grow_dir = nodes[static_cast<std::size_t>(best_n)].grow_dir + (d * (1.0f / dl));
                            nodes[static_cast<std::size_t>(best_n)].pull_count++;
                        }
                    }
                    if (!any_active) break;
                    const std::size_t cur_n = nodes.size();
                    for (std::size_t ni = 0; ni < cur_n; ++ni) {
                        if (nodes[ni].pull_count == 0) continue;
                        Vec3f gd = nodes[ni].grow_dir;
                        gd.y += 0.22f; // Subtle phototropism toward sunlight!
                        const float gl = std::max(1e-4f, std::sqrt(gd.x * gd.x + gd.y * gd.y + gd.z * gd.z));
                        gd = gd * (step_len / gl);
                        nodes[ni].child_count++;
                        nodes.push_back({nodes[ni].pos + gd, static_cast<int>(ni), 0.055f, 0, {0, 0, 0}, 0});
                    }
                }

                // 3. Da Vinci Pipe-Model bottom-up branch radii (natural root flare + realistic limb tapering!)
                std::vector<float> area(nodes.size(), 0.0045f);
                for (int ni = static_cast<int>(nodes.size()) - 1; ni > 0; --ni) {
                    const int par = nodes[static_cast<std::size_t>(ni)].parent;
                    if (par >= 0) area[static_cast<std::size_t>(par)] += area[static_cast<std::size_t>(ni)] * 1.05f;
                }
                for (std::size_t ni = 0; ni < nodes.size(); ++ni) {
                    nodes[ni].radius = std::clamp(std::sqrt(area[ni]) * 0.62f, 0.045f, total_h * 0.055f);
                }
                nodes[0].radius *= 1.45f; // Organic root flare at ground!

                // 4. Skin tapered 3D branch tubes + attach multi-angled foliage clusters at terminal twigs!
                const int sides = (lod == 0) ? 6 : 4;
                for (std::size_t ni = 1; ni < nodes.size(); ++ni) {
                    const auto& child = nodes[ni];
                    const auto& par = nodes[static_cast<std::size_t>(child.parent)];
                    Vec3f axis = child.pos - par.pos;
                    const float al = std::max(1e-4f, std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z));
                    axis = axis * (1.0f / al);
                    Vec3f ref = (std::abs(axis.y) < 0.9f) ? Vec3f{0, 1, 0} : Vec3f{1, 0, 0};
                    Vec3f u{axis.y * ref.z - axis.z * ref.y, axis.z * ref.x - axis.x * ref.z, axis.x * ref.y - axis.y * ref.x};
                    const float ul = std::max(1e-5f, std::sqrt(u.x * u.x + u.y * u.y + u.z * u.z));
                    u = u * (1.0f / ul);
                    Vec3f v{axis.y * u.z - axis.z * u.y, axis.z * u.x - axis.x * u.z, axis.x * u.y - axis.y * u.x};

                    const uint32_t vb = static_cast<uint32_t>(p->size());
                    for (int k = 0; k <= sides; ++k) {
                        const float ang = static_cast<float>(k) * 6.2831853f / static_cast<float>(sides);
                        const Vec3f radial = u * std::cos(ang) + v * std::sin(ang);
                        p->push_back(par.pos + radial * par.radius);
                        n->push_back(radial);
                        uv->push_back({static_cast<float>(k) / static_cast<float>(sides), 0.0f});
                        p->push_back(child.pos + radial * child.radius);
                        n->push_back(radial);
                        uv->push_back({static_cast<float>(k) / static_cast<float>(sides), 1.0f});
                    }
                    for (int k = 0; k < sides; ++k) {
                        const uint32_t r0 = vb + static_cast<uint32_t>(k * 2);
                        idx->push_back(r0); idx->push_back(r0 + 2); idx->push_back(r0 + 1);
                        idx->push_back(r0 + 1); idx->push_back(r0 + 2); idx->push_back(r0 + 3);
                    }

                    // Emit organic multi-angled foliage cluster cards at twig tips & upper crown nodes
                    if (child.child_count == 0 || child.pos.y > trunk_base_h + crown_h * 0.35f) {
                        const float leaf_sz = (lod == 0 ? 1.55f : 2.15f) * (crown_r * 0.28f);
                        const int cards = (child.child_count == 0) ? (lod == 0 ? 3 : 2) : 1;
                        for (int c_i = 0; c_i < cards; ++c_i) {
                            const float ya = hash_unit_f32(seed, static_cast<uint32_t>(ni * 13 + c_i), 7u) * 6.2831853f;
                            const float tilt = 0.35f + hash_unit_f32(seed, static_cast<uint32_t>(ni * 13 + c_i), 8u) * 0.55f;
                            const Vec3f ax{std::cos(ya), 0.15f, std::sin(ya)};
                            const Vec3f ay{-std::sin(ya) * tilt, std::cos(tilt), std::cos(ya) * tilt};
                            emit_card(child.pos, ax, ay, leaf_sz, leaf_sz * 0.85f);
                        }
                    }
                }
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = p;
            m->normals = n;
            m->uvs = uv;
            m->indices = idx;
            m->material_name = "SeedxelTree_" + species + "_LOD" + std::to_string(lod);
            m->residency = BufferResidency::CpuOnly;

            res.output.mesh = std::move(m);
            res.output.metadata["tree_species"] = species;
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
            const std::filesystem::path dir(param_str(node, "output_dir", "seedxel_pbr_textures"));

            std::vector<uint8_t> alb_png, nrm_png;
            if (!io::synthesize_procedural_pbr_pngs(preset, sz, alb_png, nrm_png)) {
                res.error = "Failed to synthesize PBR PNG textures for preset: " + preset;
                return res;
            }
            if (!dir.empty()) {
                std::error_code ec, ec_check;
                std::filesystem::create_directories(dir, ec);
                if (ec && !std::filesystem::is_directory(dir, ec_check)) {
                    res.error = "mat.generate_pbr_textures: cannot create output directory '" + dir.string() + "': " + ec.message();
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
                res.error = "mat.generate_pbr_textures: cannot write '" + alb_p.string() + "'";
                return res;
            }
            if (!write_png(nrm_p, nrm_png)) {
                res.error = "mat.generate_pbr_textures: cannot write '" + nrm_p.string() + "'";
                return res;
            }
            if (!inputs.empty()) res.output = inputs[0];
            res.output.metadata["pbr_preset"] = preset;
            res.output.metadata["pbr_albedo_png"] = alb_p.string();
            res.output.metadata["pbr_normal_png"] = nrm_p.string();
            res.output.metadata["pbr_bytes"] = std::to_string(alb_png.size() + nrm_png.size());
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
