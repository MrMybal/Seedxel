#include "sx/ops/geo_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace sx::ops {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

void append_mesh(std::vector<Vec3f>& dp,
                 std::vector<Vec3f>& dn,
                 std::vector<Vec2f>& duv,
                 std::vector<uint32_t>& di,
                 const PolyMesh& src,
                 const Vec3f& offset = {0, 0, 0},
                 float yaw = 0.0f,
                 const Vec3f& scale = {1, 1, 1}) {
    if (!src.positions || !src.indices) return;
    const uint32_t base = static_cast<uint32_t>(dp.size());
    const float c = std::cos(yaw), s = std::sin(yaw);
    const auto& sp = *src.positions;
    const bool has_n = src.normals && src.normals->size() == sp.size();
    const bool has_uv = src.uvs && src.uvs->size() == sp.size();
    dp.reserve(dp.size() + sp.size());
    dn.reserve(dn.size() + sp.size());
    duv.reserve(duv.size() + sp.size());
    for (std::size_t i = 0; i < sp.size(); ++i) {
        const float x = sp[i].x * scale.x, y = sp[i].y * scale.y, z = sp[i].z * scale.z;
        dp.push_back({offset.x + x * c - z * s, offset.y + y, offset.z + x * s + z * c});
        const Vec3f n = has_n ? (*src.normals)[i] : Vec3f{0.0f, 1.0f, 0.0f};
        dn.push_back(normalize({n.x * c - n.z * s, n.y, n.x * s + n.z * c}));
        duv.push_back(has_uv ? (*src.uvs)[i] : Vec2f{0.0f, 0.0f});
    }
    di.reserve(di.size() + src.indices->size());
    for (uint32_t idx : *src.indices) di.push_back(base + idx);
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
        "Generates a procedural primitive PolyMesh (box, cylinder, sphere).",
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
                        idx->push_back(a); idx->push_back(b); idx->push_back(a + 1);
                        idx->push_back(a + 1); idx->push_back(b); idx->push_back(b + 1);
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
        "Translates, rotates (Y yaw), and scales a PolyMesh.",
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
            if (inputs.empty() || !inputs[0].mesh) {
                res.error = "mesh.transform requires a PolyMesh on input 0";
                return res;
            }
            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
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
            append_mesh(*p, *n, *uv, *idx, *inputs[0].mesh, off, yaw, sc);
            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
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
        "Merges two PolyMesh inputs into a single combined PolyMesh.",
        2,
        1,
        {},
        [](const NodeInstance&, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            std::string mat = "SeedxelMerged";
            for (const auto& inp : inputs) {
                if (inp.mesh) {
                    append_mesh(*p, *n, *uv, *idx, *inp.mesh);
                    if (!inp.mesh->material_name.empty()) mat = inp.mesh->material_name;
                }
            }
            if (p->empty()) {
                res.error = "mesh.merge received no PolyMesh geometry";
                return res;
            }
            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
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
            if (inputs.empty() || !inputs[0].mesh || !inputs[0].mesh->positions || !inputs[0].mesh->indices) {
                res.error = "mesh.extrude requires a PolyMesh on input 0";
                return res;
            }
            const float dist = static_cast<float>(param_f64(node, "distance_m", 0.5));
            const float inset = static_cast<float>(std::clamp(param_f64(node, "inset", 0.15), 0.0, 0.9));
            const auto& sp = *inputs[0].mesh->positions;
            const auto& si = *inputs[0].mesh->indices;

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            for (std::size_t t = 0; t + 2 < si.size(); t += 3) {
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
                    idx->push_back(sb); idx->push_back(sb + 1); idx->push_back(sb + 2);
                    idx->push_back(sb); idx->push_back(sb + 2); idx->push_back(sb + 3);
                }
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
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
            if (inputs.empty() || !inputs[0].mesh || !inputs[0].mesh->positions || !inputs[0].mesh->indices) {
                res.error = "mesh.decimate_lod requires a PolyMesh on input 0";
                return res;
            }
            const float cell = static_cast<float>(std::clamp(param_f64(node, "cell_size_m", 1.5), 0.05, 50.0));
            const float inv = 1.0f / cell;
            const auto& sp = *inputs[0].mesh->positions;
            const auto& si = *inputs[0].mesh->indices;
            const bool has_n = inputs[0].mesh->normals && inputs[0].mesh->normals->size() == sp.size();
            const bool has_uv = inputs[0].mesh->uvs && inputs[0].mesh->uvs->size() == sp.size();

            struct Cluster {
                Vec3f pos{0, 0, 0};
                Vec3f nrm{0, 0, 0};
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

            uint32_t next_id = 0;
            for (std::size_t i = 0; i < sp.size(); ++i) {
                const uint64_t k = pack(static_cast<int32_t>(std::floor(sp[i].x * inv)),
                                        static_cast<int32_t>(std::floor(sp[i].y * inv)),
                                        static_cast<int32_t>(std::floor(sp[i].z * inv)));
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
                ++c.count;
                remap[i] = c.out_id;
            }

            auto op = std::make_shared<std::vector<Vec3f>>(next_id);
            auto on = std::make_shared<std::vector<Vec3f>>(next_id, Vec3f{0, 1, 0});
            auto ouv = std::make_shared<std::vector<Vec2f>>(next_id);
            for (const auto& [_, c] : map) {
                const float ic = 1.0f / static_cast<float>(std::max(1u, c.count));
                (*op)[c.out_id] = c.pos * ic;
                (*on)[c.out_id] = has_n ? normalize(c.nrm) : Vec3f{0, 1, 0};
                (*ouv)[c.out_id] = {c.uv.x * ic, c.uv.y * ic};
            }

            auto oi = std::make_shared<std::vector<uint32_t>>();
            oi->reserve(si.size());
            for (std::size_t t = 0; t + 2 < si.size(); t += 3) {
                const uint32_t a = remap[si[t]], b = remap[si[t + 1]], c = remap[si[t + 2]];
                if (a != b && b != c && a != c) {
                    oi->push_back(a); oi->push_back(b); oi->push_back(c);
                }
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = op; m->normals = on; m->uvs = ouv; m->indices = oi;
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
        "Generates physically-accurate hanging catenary wire curves (power lines / garlands) connecting city streetlamps or road poles.",
        1,
        1,
        {
            {"pole_height_m", "Pole Attachment Height (m)", "Cable attachment height above ground", 6.5},
            {"sag_m", "Catenary Sag (m)", "Mid-span gravity sag in meters", 0.85},
            {"segments", "Segments / Span", "Subdivisions per hanging wire span", int64_t{10}},
            {"max_span_m", "Max Span Length (m)", "Maximum distance between connected poles", 45.0},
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

            auto wires = std::make_shared<CurveNetwork>();
            for (std::size_t i = 0; i < anchors.size(); ++i) {
                wires->nodes.push_back({static_cast<uint32_t>(i), anchors[i], {}});
            }

            uint32_t eid = 0;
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
                e.start_node = static_cast<uint32_t>(i);
                e.end_node = static_cast<uint32_t>(best_j);
                e.width = 0.08f;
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
                wires->edges.push_back(std::move(e));
            }

            res.output = inputs[0];
            res.output.metadata["catenary_spans"] = std::to_string(wires->edges.size());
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
        "Copies the PolyMesh on input 0 onto every point of the PointCloud on input 1, respecting @P, @pscale, and deterministic yaw.",
        2,
        1,
        {
            {"max_copies", "Max Copies", "Safety cap on merged mesh copies", int64_t{500}},
            {"seed", "Random Yaw Seed", "Deterministic orientation variation seed", int64_t{101}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.size() < 2 || !inputs[0].mesh || !inputs[1].points || inputs[1].points->count() == 0) {
                res.error = "geo.copy_to_points requires a PolyMesh on input 0 and a PointCloud on input 1";
                return res;
            }
            const auto& proto = *inputs[0].mesh;
            const auto& pts = *inputs[1].points;
            const std::size_t cap = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_copies", 500), 1, 20000));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 101));
            const std::size_t ncopy = std::min(cap, pts.count());

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            for (std::size_t i = 0; i < ncopy; ++i) {
                const float sc = (pts.pscale && i < pts.pscale->size()) ? (*pts.pscale)[i] : 1.0f;
                const float yaw = hash_unit_f32(seed, static_cast<uint32_t>(i), 7u) * kTwoPi;
                append_mesh(*p, *n, *uv, *idx, proto, (*pts.positions)[i], yaw, {sc, sc, sc});
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            m->material_name = proto.material_name + "_Copies";
            m->residency = BufferResidency::CpuOnly;
            res.output = inputs[1];
            res.output.metadata["copy_to_points_count"] = std::to_string(ncopy);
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
        "For-Each procedural architectural grammar pass over every building: generates pitched/gabled roofs, chimneys, cornices, and street-facing balconies.",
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
}

} // namespace sx::ops
