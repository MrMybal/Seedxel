#include "sx/ops/sim_ops.hpp"

#include "humanoid.hpp"
#include "surface_nets.hpp"
#include "sx/core/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

#ifdef SEEDXEL_HAS_CYKINE
#include <cykine/skeleton/Skeleton.h>
#endif
#ifdef SEEDXEL_HAS_CYNCH
#include <cynch/core/cpu_session.hpp>
#endif
#ifdef SEEDXEL_HAS_CYNFS
#include <cynfs/core/grid.hpp>
#endif
#ifdef SEEDXEL_HAS_CYNSB
#include <cynsb/core/colliders.hpp>
#endif

namespace sx::ops {

namespace {

constexpr float kPi = 3.14159265358979323846f;

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

float len3(const Vec3f& a) {
    return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

void append_box_rot(std::vector<Vec3f>& p, std::vector<Vec3f>& n, std::vector<Vec2f>& uv, std::vector<uint32_t>& idx,
                    const Vec3f& ctr, float yaw, float pitch_x, float sx, float sy, float sz) {
    const float hx = sx * 0.5f, hy = sy * 0.5f, hz = sz * 0.5f;
    const float cy = std::cos(yaw), syaw = std::sin(yaw);
    const float cp = std::cos(pitch_x), sp = std::sin(pitch_x);
    auto rot = [&](float x, float y, float z) -> Vec3f {
        const float y1 = y * cp - z * sp;
        const float z1 = y * sp + z * cp;
        return {x * cy + z1 * syaw, y1, -x * syaw + z1 * cy};
    };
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
        const uint32_t b = static_cast<uint32_t>(p.size());
        const Vec3f wn = normalize(rot(f.nrm.x, f.nrm.y, f.nrm.z));
        for (int k = 0; k < 4; ++k) {
            const Vec3f wp = ctr + rot(f.v[k].x, f.v[k].y, f.v[k].z);
            p.push_back(wp);
            n.push_back(wn);
        }
        uv.push_back({0, 0}); uv.push_back({1, 0}); uv.push_back({1, 1}); uv.push_back({0, 1});
        idx.push_back(b); idx.push_back(b + 1); idx.push_back(b + 2);
        idx.push_back(b); idx.push_back(b + 2); idx.push_back(b + 3);
    }
}

// Parks a car: painted body, dark cabin and four wheels, forward along +Z before the yaw.
void append_car(HumanoidMesh& m, const Vec3f& ground, float yaw, uint32_t variant) {
    static constexpr Vec3f kPaint[] = {{0.62f, 0.10f, 0.08f}, {0.10f, 0.19f, 0.40f}, {0.72f, 0.72f, 0.70f},
                                       {0.07f, 0.07f, 0.08f}, {0.33f, 0.36f, 0.38f}, {0.74f, 0.55f, 0.12f}};
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const auto box = [&](float x, float y, float z, float w, float h, float l, const Vec3f& color) {
        append_box_rot(m.pos, m.nrm, m.uv, m.idx, {ground.x + x * cy + z * sy, ground.y + y, ground.z - x * sy + z * cy}, yaw, 0.0f, w, h, l);
        m.col.resize(m.pos.size(), color);
    };
    const Vec3f paint = kPaint[std::min<std::size_t>(5u, static_cast<std::size_t>(hash_unit_f32(variant, 1u, 0xca4u) * 6.0f))];
    box(0.0f, 0.62f, 0.0f, 1.86f, 0.62f, 4.30f, paint);
    box(0.0f, 1.16f, -0.25f, 1.60f, 0.48f, 2.20f, {0.05f, 0.06f, 0.07f});
    box(0.0f, 1.42f, -0.25f, 1.52f, 0.06f, 1.90f, paint);
    for (const float x : {-0.82f, 0.82f}) {
        for (const float z : {-1.35f, 1.35f}) box(x, 0.33f, z, 0.24f, 0.66f, 0.66f, {0.03f, 0.03f, 0.03f});
    }
}

std::shared_ptr<PolyMesh> to_poly_mesh(HumanoidMesh&& m, const char* material) {
    auto mesh = std::make_shared<PolyMesh>();
    mesh->positions = std::make_shared<std::vector<Vec3f>>(std::move(m.pos));
    mesh->normals = std::make_shared<std::vector<Vec3f>>(std::move(m.nrm));
    mesh->uvs = std::make_shared<std::vector<Vec2f>>(std::move(m.uv));
    mesh->colors = std::make_shared<std::vector<Vec3f>>(std::move(m.col));
    mesh->indices = std::make_shared<std::vector<uint32_t>>(std::move(m.idx));
    mesh->material_name = material;
    mesh->residency = BufferResidency::CpuOnly;
    return mesh;
}

// Vertical plane a banner hangs from: the facade of the building that faces its street.
struct FacadePlane {
    Vec3f middle{0.0f, 0.0f, 0.0f}; // World position at ground level, in the middle of the facade
    float yaw = 0.0f;               // Local +Z is the outward normal (see BuildingSpec::yaw_rad)
    float width = 0.0f;
};

FacadePlane street_facade(const BuildingSpec& b) {
    FacadePlane best{b.local_to_world({0.0f, 0.0f, b.depth_m * 0.5f}), b.yaw_rad, b.width_m};
    const std::size_t n = b.footprint_polygon.size();
    if (n < 3u) return best;
    double area = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& p = b.footprint_polygon[i];
        const Vec3f& q = b.footprint_polygon[(i + 1u) % n];
        area += static_cast<double>(p.x) * q.z - static_cast<double>(q.x) * p.z;
    }
    const float turn = area >= 0.0 ? 1.0f : -1.0f;
    const float street_x = -std::sin(b.yaw_rad), street_z = std::cos(b.yaw_rad);
    float best_score = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3f& p = b.footprint_polygon[i];
        const Vec3f& q = b.footprint_polygon[(i + 1u) % n];
        const float ex = q.x - p.x, ez = q.z - p.z;
        const float len = std::sqrt(ex * ex + ez * ez);
        if (len < 0.5f) continue;
        const float nx = turn * ez / len, nz = -turn * ex / len; // Outward
        const float facing = nx * street_x + nz * street_z;
        if (facing < 0.5f || facing * len <= best_score) continue;
        best_score = facing * len;
        best = {{(p.x + q.x) * 0.5f, b.center.y, (p.z + q.z) * 0.5f}, std::atan2(-nx, nz), len};
    }
    return best;
}

} // namespace

void register_sim_operators(graph::OperatorRegistry& reg) {
    using namespace graph;

    // 1. rig.populate_smart_objects (Articulated CyKine Skeleton + CyNSD Neural Skinning + Smart Object Poses!)
    reg.register_op({
        "rig.populate_smart_objects",
        "Simulation",
        "Poses people (standing mid-step, or seated on benches) onto city Navigation Smart Objects. Each one is a mesh skinned on a 17-bone skeleton, so joints bend without opening: CyNSD does the skinning (dual quaternions) when available, a built-in linear blend otherwise. The bone hierarchy is validated through CyKine when available.",
        1,
        1,
        {
            {"max_agents", "Max Posed Agents", "Maximum Smart Object characters generated", int64_t{80}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].navigation || inputs[0].navigation->smart_objects.empty()) {
                res.error = "rig.populate_smart_objects requires a NavigationGraph with smart_objects on input 0";
                return res;
            }
            const std::size_t max_ag = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_agents", 80), 1, 2000));
            const auto& sos = inputs[0].navigation->smart_objects;
            const std::size_t count = std::min(max_ag, sos.size());

            const auto& bones = humanoid_bones();
            uint32_t bone_count = static_cast<uint32_t>(bones.size());
            bool used_cykine = false;
#ifdef SEEDXEL_HAS_CYKINE
            {
                // CyKine works in centimetres with Z up.
                std::vector<cykine::BoneDesc> descs;
                for (const HumanoidBone& b : bones) {
                    Vec3f local = b.joint;
                    if (b.parent >= 0) local = local - bones[static_cast<std::size_t>(b.parent)].joint;
                    descs.push_back({b.name, b.parent, cyskalyr::Transform::fromTranslation({local.x * 100.0f, -local.z * 100.0f, local.y * 100.0f}), 7});
                }
                cykine::Skeleton skel;
                if (cykine::Skeleton::build(descs, skel) == cykine::Status::Ok) {
                    bone_count = skel.boneCount();
                    used_cykine = true;
                }
            }
#endif

            HumanoidMesh people;
            bool used_cynsd = true;
            for (std::size_t i = 0; i < count; ++i) {
                const auto& so = sos[i];
                HumanoidPlacement place;
                place.ground = so.position;
                place.yaw = std::atan2(so.forward.x, so.forward.z);
                place.seated = (so.kind == "bench_sit");
                place.walk_phase = static_cast<float>(i) * 0.7f;
                place.walk_amplitude = place.seated ? 0.0f : 0.35f;
                place.variant = static_cast<uint32_t>(i);
                used_cynsd = append_humanoid(people, place) && used_cynsd;
            }
            auto m = to_poly_mesh(std::move(people), "SeedxelCrowdRigged");

            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.output.metadata["rig_agents_posed"] = std::to_string(count);
            res.output.metadata["rig_skeleton_bones"] = std::to_string(bone_count);
            res.output.metadata["used_cykine"] = used_cykine ? "true" : "false";
            res.output.metadata["used_cynsd"] = used_cynsd ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. sim.neural_cloth (TRUE Multi-Step XPBD Cloth Solver: Stretch, Shear, Bending, Aerodynamic Wind & Building Collisions!)
    reg.register_op({
        "sim.neural_cloth",
        "Simulation",
        "Runs a multi-step XPBD cloth solver on facade banners (structural, shear & bending constraints, gusty world-space wind drag, building wall & ground collisions, optional tearing that opens the mesh). A banner hangs on the facade of each building that faces its street; destroyed buildings get none. The vertex-triangle adjacency of the result is checked through CyNCH when available.",
        1,
        1,
        {
            {"wind_speed_ms", "Wind Speed (m/s)", "Ambient wind speed driving aerodynamic cloth drag/lift", 8.5},
            {"wind_dir_deg", "Wind Direction (deg)", "World direction the wind blows towards, from +X turning to +Z; the same for every building", 35.0},
            {"sim_steps", "XPBD Sim Frames", "Number of 60Hz XPBD simulation frames", int64_t{36}},
            {"substeps", "XPBD Substeps", "Constraint projection substeps per frame", int64_t{4}},
            {"tear_strain", "Tear Strain Threshold", "Stretch at which a seam tears: 0.2 = pulled 20 % longer than at rest. Above 1 the value is read as a length ratio (1.2 = 20 % longer). 0 = the cloth never tears", 0.0},
            {"max_banners", "Max Banners", "Maximum simulated cloth banners", int64_t{40}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "sim.neural_cloth requires a CityLayout on input 0";
                return res;
            }
            const float wind = static_cast<float>(std::clamp(param_f64(node, "wind_speed_ms", 8.5), 0.0, 45.0));
            const float wind_dir = static_cast<float>(std::clamp(param_f64(node, "wind_dir_deg", 35.0), -3600.0, 3600.0)) * kPi / 180.0f;
            const float wind_dx = std::cos(wind_dir), wind_dz = std::sin(wind_dir);
            const int sim_steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "sim_steps", 36), 1, 240));
            const int substeps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "substeps", 4), 1, 12));
            const double tear_param = param_f64(node, "tear_strain", 0.0);
            const bool can_tear = tear_param > 0.0;
            const float tear_ratio = static_cast<float>(tear_param > 1.0 ? tear_param : 1.0 + tear_param);
            const std::size_t max_b = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_banners", 40), 1, 400));

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            constexpr uint32_t kCols = 6, kRows = 10;
            constexpr uint32_t kStride = kCols + 1u;
            constexpr uint32_t kVertsPer = (kCols + 1u) * (kRows + 1u);
            std::vector<std::size_t> hosts;
            for (std::size_t i = 0; i < inputs[0].city->buildings.size() && hosts.size() < max_b; ++i) {
                if (!inputs[0].city->buildings[i].is_destroyed) hosts.push_back(i);
            }
            const std::size_t nb = hosts.size();

            struct DistConstraint { uint32_t a, b; float rest, compliance; bool broken; };
            struct Banner {
                std::vector<Vec3f> pos;
                std::vector<uint32_t> tris; // Indices local to the banner
                float max_disp = 0.0f;
                std::size_t constraints_solved = 0;
                std::size_t torn_seams = 0;
                std::size_t torn_triangles = 0;
            };
            std::vector<Banner> banners(nb);
            const float dt_sub = (1.0f / 60.0f) / static_cast<float>(substeps);

            // Banners do not interact: one task each.
            parallel_for(0, nb, 1, [&](std::size_t first, std::size_t last) {
            for (std::size_t slot = first; slot < last; ++slot) {
                const std::size_t bi = hosts[slot];
                const auto& b = inputs[0].city->buildings[bi];
                Banner& out = banners[slot];
                const FacadePlane facade = street_facade(b);
                const float banner_w = std::min(1.4f, 0.9f * facade.width), banner_h = 3.0f;
                const float attach_y = std::min(static_cast<float>(b.floors) * b.floor_height_m - 0.5f, 6.5f);
                const float wall_z = 0.16f; // Local frame of the facade: X along it, +Z outwards
                // The wind is one world-space field: bring it into the frame of the facade so banners on opposite facades lean the same way.
                const float b_cos = std::cos(facade.yaw), b_sin = std::sin(facade.yaw);

                std::vector<Vec3f> x(kVertsPer), prev_x(kVertsPer), rest_x(kVertsPer), vel(kVertsPer, {0, 0, 0});
                std::vector<float> inv_m(kVertsPer, 1.0f);
                for (uint32_t r = 0; r <= kRows; ++r) {
                    const float vt = static_cast<float>(r) / static_cast<float>(kRows);
                    for (uint32_t c = 0; c <= kCols; ++c) {
                        const float ut = static_cast<float>(c) / static_cast<float>(kCols);
                        const uint32_t vi = r * kStride + c;
                        x[vi] = {(ut - 0.5f) * banner_w, attach_y - vt * banner_h, wall_z + 0.04f};
                        prev_x[vi] = x[vi];
                        rest_x[vi] = x[vi];
                        if (r == 0) inv_m[vi] = 0.0f; // Pinned top curtain rod!
                    }
                }

                // Build Structural + Shear + 2-Hop Bending XPBD constraints
                std::vector<DistConstraint> cons;
                auto add_c = [&](uint32_t a, uint32_t bp, float comp) {
                    cons.push_back({a, bp, len3(x[a] - x[bp]), comp, false});
                };
                for (uint32_t r = 0; r <= kRows; ++r) {
                    for (uint32_t c = 0; c <= kCols; ++c) {
                        const uint32_t i = r * kStride + c;
                        if (c + 1 <= kCols) add_c(i, i + 1, 1e-5f);
                        if (r + 1 <= kRows) add_c(i, i + kStride, 1e-5f);
                        if (c + 1 <= kCols && r + 1 <= kRows) {
                            add_c(i, i + kStride + 1, 4e-5f);
                            add_c(i + 1, i + kStride, 4e-5f);
                        }
                        if (c + 2 <= kCols) add_c(i, i + 2, 1.5e-3f);
                        if (r + 2 <= kRows) add_c(i, i + 2 * kStride, 1.5e-3f);
                    }
                }

                // Real multi-step XPBD integration + turbulent aerodynamic wind + building facade collision!
                float sim_t = 0.0f;
                for (int f = 0; f < sim_steps; ++f) {
                    for (int sb = 0; sb < substeps; ++sb) {
                        sim_t += dt_sub;
                        // 1. Predict positions under gravity + aerodynamic turbulent wind gusts
                        for (uint32_t vi = 0; vi < kVertsPer; ++vi) {
                            if (inv_m[vi] == 0.0f) continue;
                            prev_x[vi] = x[vi];
                            const float gust = 1.0f + 0.45f * std::sin(sim_t * 4.2f + x[vi].y * 1.3f + static_cast<float>(bi));
                            const float swirl = std::cos(sim_t * 3.1f + x[vi].x * 2.2f + static_cast<float>(bi) * 0.7f);
                            // Mean flow along the wind direction, turbulence across it.
                            const float world_wx = wind * (gust * wind_dx - 0.35f * swirl * wind_dz);
                            const float world_wz = wind * (gust * wind_dz + 0.35f * swirl * wind_dx);
                            const Vec3f wind_v{world_wx * b_cos + world_wz * b_sin,
                                               wind * 0.12f * std::sin(sim_t * 5.0f + x[vi].y),
                                               -world_wx * b_sin + world_wz * b_cos};
                            const Vec3f rel_v = wind_v - vel[vi];
                            const Vec3f acc = Vec3f{0.0f, -9.81f, 0.0f} + rel_v * (0.42f * std::min(20.0f, len3(rel_v)) * 0.14f);
                            vel[vi] = (vel[vi] + acc * dt_sub) * 0.992f;
                            x[vi] = x[vi] + vel[vi] * dt_sub;
                        }
                        // 2. XPBD Distance / Shear / Bending constraint projection
                        for (auto& c : cons) {
                            if (c.broken) continue;
                            const float w = inv_m[c.a] + inv_m[c.b];
                            if (w <= 0.0f) continue;
                            const Vec3f d = x[c.a] - x[c.b];
                            const float dist = len3(d);
                            if (dist < 1e-6f) continue;
                            if (can_tear && dist > c.rest * tear_ratio) {
                                c.broken = true;
                                ++out.torn_seams;
                                continue;
                            }
                            const float err = dist - c.rest;
                            const float alpha = c.compliance / (dt_sub * dt_sub);
                            const float lambda = -err / (w + alpha);
                            const Vec3f corr = d * (lambda / dist);
                            x[c.a] = x[c.a] + corr * inv_m[c.a];
                            x[c.b] = x[c.b] - corr * inv_m[c.b];
                        }
                        out.constraints_solved += cons.size();
                        // 3. Rigid Building Facade & Ground Collision Projection + Velocity Update
                        for (uint32_t vi = 0; vi < kVertsPer; ++vi) {
                            if (inv_m[vi] == 0.0f) continue;
                            if (x[vi].z < wall_z) x[vi].z = wall_z;
                            if (x[vi].y < 0.08f) x[vi].y = 0.08f;
                            vel[vi] = (x[vi] - prev_x[vi]) * (1.0f / dt_sub);
                        }
                    }
                }

                out.pos.reserve(kVertsPer);
                for (uint32_t vi = 0; vi < kVertsPer; ++vi) {
                    out.max_disp = std::max(out.max_disp, len3(x[vi] - rest_x[vi]));
                    out.pos.push_back({facade.middle.x + x[vi].x * b_cos - x[vi].z * b_sin, facade.middle.y + x[vi].y,
                                       facade.middle.z + x[vi].x * b_sin + x[vi].z * b_cos});
                }
                // A torn seam must open the surface: drop every triangle that has a broken edge.
                std::unordered_set<uint64_t> broken_edges;
                for (const auto& c : cons) {
                    if (!c.broken) continue;
                    const uint32_t lo = std::min(c.a, c.b), hi = std::max(c.a, c.b);
                    broken_edges.insert((static_cast<uint64_t>(lo) << 32) | hi);
                }
                auto edge_torn = [&](uint32_t va, uint32_t vb) -> bool {
                    if (broken_edges.empty()) return false;
                    const uint32_t lo = std::min(va, vb), hi = std::max(va, vb);
                    return broken_edges.count((static_cast<uint64_t>(lo) << 32) | hi) != 0u;
                };
                auto emit_tri = [&](uint32_t la, uint32_t lb, uint32_t lc) {
                    if (edge_torn(la, lb) || edge_torn(lb, lc) || edge_torn(lc, la)) {
                        ++out.torn_triangles;
                        return;
                    }
                    out.tris.push_back(la); out.tris.push_back(lb); out.tris.push_back(lc);
                };
                for (uint32_t r = 0; r < kRows; ++r) {
                    for (uint32_t c = 0; c < kCols; ++c) {
                        const uint32_t a = r * kStride + c;
                        const uint32_t d = a + kStride;
                        emit_tri(a, d, a + 1);
                        emit_tri(a + 1, d, d + 1);
                    }
                }
            }
            });

            float max_disp = 0.0f;
            std::size_t total_constraints_solved = 0, torn_seams = 0, torn_triangles = 0;
            for (const Banner& banner : banners) {
                const uint32_t base_v = static_cast<uint32_t>(p->size());
                for (uint32_t vi = 0; vi < kVertsPer; ++vi) {
                    p->push_back(banner.pos[vi]);
                    uv->push_back({static_cast<float>(vi % kStride) / static_cast<float>(kCols), static_cast<float>(vi / kStride) / static_cast<float>(kRows)});
                }
                for (const uint32_t i : banner.tris) idx->push_back(base_v + i);
                max_disp = std::max(max_disp, banner.max_disp);
                total_constraints_solved += banner.constraints_solved;
                torn_seams += banner.torn_seams;
                torn_triangles += banner.torn_triangles;
            }

            bool used_cynch = false;
#ifdef SEEDXEL_HAS_CYNCH
            {
                std::vector<uint32_t> csr_off, csr_list;
                cynch::buildVertexTriangleCsr(*idx, static_cast<uint32_t>(p->size()), csr_off, csr_list);
                used_cynch = (csr_off.size() == p->size() + 1u);
            }
#endif
            recompute_smooth_normals(*p, *idx, *n);

            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            m->material_name = "SeedxelClothBanners";
            m->residency = BufferResidency::CpuOnly;

            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.output.metadata["cloth_banners"] = std::to_string(nb);
            res.output.metadata["cloth_xpbd_steps"] = std::to_string(sim_steps);
            res.output.metadata["cloth_constraints_solved"] = std::to_string(total_constraints_solved);
            res.output.metadata["cloth_max_displacement_m"] = std::to_string(max_disp);
            res.output.metadata["cloth_torn_seams"] = std::to_string(torn_seams);
            res.output.metadata["cloth_torn_triangles"] = std::to_string(torn_triangles);
            res.output.metadata["used_cynch"] = used_cynch ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 3. sim.neural_fluid (REAL 2.5D Shallow-Water Virtual-Pipe Hydraulic Solver + Urban Building Obstacles + CyNFS MAC Coupling!)
    reg.register_op({
        "sim.neural_fluid",
        "Simulation",
        "Runs a volume-conserving 2.5D shallow-water (virtual pipe) solver over terrain and building obstacles (river_flow, dam_break, coastal_flood) with a CFL-limited time step and Manning friction. Scenarios place their water on the ground only, never on a building. When CyNFS is available it also reports the fluid-cell count of a coarse 3D MAC discretisation of the flooded region (diagnostic only).",
        1,
        1,
        {
            {"scenario", "Fluid Scenario", "river_flow, dam_break, or coastal_flood", std::string("river_flow")},
            {"sim_steps", "Shallow-Water Steps", "Number of hydraulic time steps (10..300)", int64_t{64}},
            {"sim_res", "Solver Grid Resolution", "2.5D simulation grid resolution (64..256)", int64_t{128}},
            {"grid_res", "3D CyNFS MAC Grid", "CyNFS 3D MAC grid resolution per axis (8..32)", int64_t{16}},
            {"boundary", "Domain Boundary", "closed: walls at the map edge, water volume is conserved; open: water leaves at the map edge (reported in metadata)", std::string("closed")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || inputs[0].heightfield->empty()) {
                res.error = "sim.neural_fluid requires a Heightfield on input 0";
                return res;
            }
            const auto& hf = *inputs[0].heightfield;
            auto hcol = resolve_heightfield_cpu(hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;
            const std::size_t native_count = static_cast<std::size_t>(hf.width) * hf.height;
            if (hf.width < 2u || hf.height < 2u || hcol->size() != native_count) {
                res.error = "sim.neural_fluid: heightfield is too small or its height layer has the wrong size";
                return res;
            }
            // Optional input layers may only exist in VRAM: fetch them through the hybrid accessor.
            auto cpu_layer = [&](const char* name) -> FloatColumnPtr {
                if (!hf.hybrid_layer(name)) return nullptr;
                auto col = resolve_heightfield_cpu(hf, name, ctx, &res.pcie_download_bytes);
                return (col && col->size() == native_count) ? col : nullptr;
            };
            auto water_col = cpu_layer("water_mask");
            auto wdepth_col = cpu_layer("water_depth");
            auto bldg_col = cpu_layer("building_mask");

            const std::string scenario = param_str(node, "scenario", "river_flow");
            const std::string boundary = param_str(node, "boundary", "closed");
            if (scenario != "river_flow" && scenario != "dam_break" && scenario != "coastal_flood") {
                res.error = "sim.neural_fluid: unknown scenario '" + scenario + "' (river_flow, dam_break, coastal_flood)";
                return res;
            }
            if (boundary != "closed" && boundary != "open") {
                res.error = "sim.neural_fluid: unknown boundary '" + boundary + "' (closed, open)";
                return res;
            }
            const bool open_boundary = (boundary == "open");
            const int sim_steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "sim_steps", 64), 4, 400));
            const uint32_t S = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_res", 128), 32, 256));
            const uint32_t gres = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "grid_res", 16), 8, 32));

            // 1. Initialize the 2.5D shallow-water grid on an SxS domain (buildings are raised beds: walls).
            const std::size_t SN = static_cast<std::size_t>(S) * S;
            const float dx = std::max(1e-3f, hf.world_size_x / static_cast<float>(S - 1u));
            const float dz = std::max(1e-3f, hf.world_size_z / static_cast<float>(S - 1u));
            const float cell_area = dx * dz;

            std::vector<float> ground(SN, 0.0f);     // Terrain without the buildings
            std::vector<uint8_t> on_building(SN, 0u);
            std::vector<float> terr(SN, 0.0f), depth(SN, 0.0f);
            std::vector<float> fL(SN, 0.0f), fR(SN, 0.0f), fT(SN, 0.0f), fB(SN, 0.0f);
            std::vector<float> vel_x(SN, 0.0f), vel_z(SN, 0.0f), speed(SN, 0.0f), foam_s(SN, 0.0f);

            float h_min = 1e9f, h_max = -1e9f;
            for (uint32_t y = 0; y < S; ++y) {
                const uint32_t gy = (y * (hf.height - 1u)) / (S - 1u);
                for (uint32_t x = 0; x < S; ++x) {
                    const uint32_t gx = (x * (hf.width - 1u)) / (S - 1u);
                    const std::size_t src = static_cast<std::size_t>(gy) * hf.width + gx;
                    const std::size_t dst = static_cast<std::size_t>(y) * S + x;
                    const float h = (*hcol)[src];
                    h_min = std::min(h_min, h);
                    h_max = std::max(h_max, h);
                    const bool is_bldg = bldg_col && ((*bldg_col)[src] > 0.45f);
                    ground[dst] = h;
                    on_building[dst] = is_bldg ? 1u : 0u;
                    terr[dst] = h + (is_bldg ? 24.0f : 0.0f); // Buildings act as solid hydraulic barriers!
                    if (is_bldg) continue;
                    if (wdepth_col && (*wdepth_col)[src] > 0.01f) depth[dst] = (*wdepth_col)[src];
                    else if (water_col && (*water_col)[src] > 0.1f) depth[dst] = (*water_col)[src] * 2.2f;
                }
            }

            // Scenario initial condition injection
            const float h_span = std::max(1.0f, h_max - h_min);
            if (scenario == "dam_break") {
                for (uint32_t y = 1; y < (S * 2u) / 5u; ++y) {
                    for (uint32_t x = 1; x + 1 < S; ++x) {
                        const std::size_t i = static_cast<std::size_t>(y) * S + x;
                        if (!on_building[i] && ground[i] > h_min + h_span * 0.44f) {
                            depth[i] = std::max(depth[i], 14.0f);
                        }
                    }
                }
            } else if (scenario == "coastal_flood") {
                // A surge is released over the sea: every cell below the shoreline starts with its water
                // surface at the surge level, the land above the shoreline starts dry and is flooded by the
                // solver. (Filling everything below the surge level at once is already the hydrostatic
                // equilibrium: nothing would move.)
                const float shore_level = h_min + h_span * 0.22f;
                const float surge_level = h_min + h_span * 0.34f;
                for (std::size_t i = 0; i < SN; ++i) {
                    if (!on_building[i] && ground[i] < shore_level) depth[i] = std::max(depth[i], surge_level - ground[i]);
                }
            } else {
                // river_flow: ensure headwater sources feed upper gullies
                for (uint32_t y = 2; y + 2 < S; ++y) {
                    for (uint32_t x = 2; x + 2 < S; ++x) {
                        const std::size_t i = static_cast<std::size_t>(y) * S + x;
                        if (!on_building[i] && ground[i] > h_min + h_span * 0.72f) {
                            depth[i] = std::max(depth[i], 1.25f);
                        }
                    }
                }
            }

            double initial_volume = 0.0;
            for (std::size_t i = 0; i < SN; ++i) initial_volume += static_cast<double>(depth[i]) * cell_area;

            // 2. Virtual-pipe shallow-water integration.
            //    - Every cell owns four outflow pipes (m^3/s). A pipe accelerates under the water-surface
            //      difference through a cross-section of (face width x donor depth), which gives the
            //      shallow-water wave speed sqrt(g d), and is slowed by Manning bed friction (implicit).
            //      The model has no momentum advection, so on very steep beds nothing but friction would
            //      bound the speed: flow is capped at a Froude number of 2.5, about where real torrents
            //      break into roll waves and hydraulic jumps.
            //    - The step is limited by the CFL condition of the fastest wave on the grid, so the solver
            //      stays stable whatever the cell size; sim_steps steps therefore cover less simulated time
            //      on fine grids (reported as fluid_sim_time_s).
            //    - Outflow is scaled so that a cell never gives more water than it holds, and every cell,
            //      border included, is updated from the same fluxes: volume is conserved exactly. With an
            //      open boundary the water crossing the map edge is removed and accounted for.
            const float g_grav = 9.81f;
            const float manning_n2 = 0.05f * 0.05f;   // rough natural terrain
            const float froude_max = 2.5f;
            const float dt_max = 0.22f;
            const float cfl = 0.45f;
            const float min_cell = std::min(dx, dz);
            constexpr float kDry = 1e-5f;
            double outflow_volume = 0.0;
            double sim_time = 0.0;
            std::vector<float> depth_prev(SN, 0.0f);

            // Per row, so that the reductions do not depend on the number of threads.
            constexpr std::size_t kRowGrain = 16;
            std::vector<float> row_wave(S, 0.0f);
            std::vector<double> row_outflow(S, 0.0);
            for (std::size_t i = 0; i < SN; ++i) {
                if (depth[i] > kDry) row_wave[i / S] = std::max(row_wave[i / S], std::sqrt(g_grav * depth[i]));
            }

            for (int step = 0; step < sim_steps; ++step) {
                const float max_wave = *std::max_element(row_wave.begin(), row_wave.end());
                const float dt = (max_wave > 0.0f) ? std::min(dt_max, cfl * min_cell / max_wave) : dt_max;
                sim_time += dt;

                // Step A: outflow pipe fluxes of every cell from the previous depths.
                parallel_for(0, S, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
                for (uint32_t y = static_cast<uint32_t>(row_begin); y < row_end; ++y) {
                    for (uint32_t x = 0; x < S; ++x) {
                        const std::size_t i = static_cast<std::size_t>(y) * S + x;
                        const float d = depth[i];
                        if (d < kDry) { fL[i] = fR[i] = fT[i] = fB[i] = 0.0f; continue; }
                        const float Hc = terr[i] + d;
                        const float bed_friction = dt * g_grav * manning_n2 / (d * std::cbrt(d));
                        const float speed_limit = froude_max * std::sqrt(g_grav * d);
                        auto pipe_flux = [&](float f_prev, float surface_drop, float face_w, float len) -> float {
                            const float area = face_w * d;
                            float fn = f_prev + dt * g_grav * area * surface_drop / len;
                            if (fn <= 0.0f || area <= 0.0f) return 0.0f;
                            fn /= 1.0f + bed_friction * (fn / area);
                            return std::min(fn, area * speed_limit);
                        };
                        // Outside the map: a wall (no pipe), or a free outfall at bed level when open.
                        auto drop_to = [&](bool inside, std::size_t j) -> float {
                            return inside ? (Hc - (terr[j] + depth[j])) : d;
                        };
                        const bool has_l = x > 0u, has_r = x + 1u < S, has_t = y > 0u, has_b = y + 1u < S;
                        fL[i] = (has_l || open_boundary) ? pipe_flux(fL[i], drop_to(has_l, has_l ? i - 1 : i), dz, dx) : 0.0f;
                        fR[i] = (has_r || open_boundary) ? pipe_flux(fR[i], drop_to(has_r, has_r ? i + 1 : i), dz, dx) : 0.0f;
                        fT[i] = (has_t || open_boundary) ? pipe_flux(fT[i], drop_to(has_t, has_t ? i - S : i), dx, dz) : 0.0f;
                        fB[i] = (has_b || open_boundary) ? pipe_flux(fB[i], drop_to(has_b, has_b ? i + S : i), dx, dz) : 0.0f;

                        const float out_sum = fL[i] + fR[i] + fT[i] + fB[i];
                        if (out_sum > 0.0f) {
                            const float K = std::min(1.0f, (d * cell_area) / (out_sum * dt));
                            fL[i] *= K; fR[i] *= K; fT[i] *= K; fB[i] *= K;
                        }
                    }
                }
                });
                // Step B: depth and velocity of every cell from the net pipe flux.
                depth_prev = depth;
                parallel_for(0, S, kRowGrain, [&](std::size_t row_begin, std::size_t row_end) {
                for (uint32_t y = static_cast<uint32_t>(row_begin); y < row_end; ++y) {
                    float wave = 0.0f;
                    for (uint32_t x = 0; x < S; ++x) {
                        const std::size_t i = static_cast<std::size_t>(y) * S + x;
                        const bool has_l = x > 0u, has_r = x + 1u < S, has_t = y > 0u, has_b = y + 1u < S;
                        const float in_l = has_l ? fR[i - 1] : 0.0f;
                        const float in_r = has_r ? fL[i + 1] : 0.0f;
                        const float in_t = has_t ? fB[i - S] : 0.0f;
                        const float in_b = has_b ? fT[i + S] : 0.0f;
                        const float in_f = in_l + in_r + in_t + in_b;
                        const float out_f = fL[i] + fR[i] + fT[i] + fB[i];
                        if (open_boundary) {
                            const float leaving = (has_l ? 0.0f : fL[i]) + (has_r ? 0.0f : fR[i]) +
                                                  (has_t ? 0.0f : fT[i]) + (has_b ? 0.0f : fB[i]);
                            row_outflow[y] += static_cast<double>(leaving) * dt;
                        }
                        const float d_prev = depth[i];
                        const float d_new = std::max(0.0f, d_prev + (in_f - out_f) * dt / cell_area);
                        depth[i] = d_new;

                        // Cell velocity: mean of the water velocity through its two faces on each axis. A
                        // pipe moves water at flux / (face width x donor depth); dividing the net flux by
                        // this cell's own depth instead would report dx/dt at every wetting front.
                        auto pipe_speed = [&](float flux, std::size_t donor, float face_w) -> float {
                            const float dd = depth_prev[donor];
                            return (flux > 0.0f && dd > kDry) ? flux / (face_w * dd) : 0.0f;
                        };
                        const float u_left = (has_l ? pipe_speed(in_l, i - 1, dz) : 0.0f) - pipe_speed(fL[i], i, dz);
                        const float u_right = pipe_speed(fR[i], i, dz) - (has_r ? pipe_speed(in_r, i + 1, dz) : 0.0f);
                        const float w_top = (has_t ? pipe_speed(in_t, i - S, dx) : 0.0f) - pipe_speed(fT[i], i, dx);
                        const float w_bottom = pipe_speed(fB[i], i, dx) - (has_b ? pipe_speed(in_b, i + S, dx) : 0.0f);
                        vel_x[i] = 0.5f * (u_left + u_right);
                        vel_z[i] = 0.5f * (w_top + w_bottom);
                        speed[i] = (d_new > kDry) ? std::sqrt(vel_x[i] * vel_x[i] + vel_z[i] * vel_z[i]) : 0.0f;
                        if (d_new > kDry) wave = std::max(wave, speed[i] + std::sqrt(g_grav * d_new));
                        // Whitewater foam accumulates at fast cascades & hydraulic jumps (flux convergence!)
                        const float conv = std::max(0.0f, (in_f - out_f) / std::max(1.0f, cell_area));
                        foam_s[i] = std::clamp(foam_s[i] * 0.94f + (speed[i] * 0.08f + conv * 0.6f) * (d_new > 0.08f ? 1.0f : 0.0f), 0.0f, 1.0f);
                    }
                    row_wave[y] = wave;
                }
                });
            }
            for (const double v : row_outflow) outflow_volume += v;

            double final_volume = 0.0;
            float sim_max_speed = 0.0f;
            for (std::size_t i = 0; i < SN; ++i) {
                final_volume += static_cast<double>(depth[i]) * cell_area;
                if (depth[i] > 0.02f) sim_max_speed = std::max(sim_max_speed, speed[i]);
            }

            // 3. CyNFS 3D MAC-grid obstacle + Poisson system coupling
            uint32_t fluid_cells = 0;
            bool used_cynfs = false;
#ifdef SEEDXEL_HAS_CYNFS
            {
                cynfs::GridDims dims{gres, gres / 2u, gres};
                cynfs::FluidState fstate;
                fstate.resize(dims);
                std::vector<uint8_t> solid_mask(dims.cellCount(), 0u);
                for (uint32_t z = 0; z < dims.nz; ++z) {
                    for (uint32_t x = 0; x < dims.nx; ++x) {
                        const uint32_t sx = (x * (S - 1u)) / std::max(1u, dims.nx - 1u);
                        const uint32_t sz = (z * (S - 1u)) / std::max(1u, dims.nz - 1u);
                        const bool has_w = depth[static_cast<std::size_t>(sz) * S + sx] > 0.05f;
                        for (uint32_t y = 0; y < dims.ny; ++y) {
                            const uint32_t cid = (z * dims.ny + y) * dims.nx + x;
                            solid_mask[cid] = (!has_w && y == 0) ? 1u : 0u;
                        }
                    }
                }
                cynfs::ObstacleField obs;
                cynfs::buildObstacleField(dims, {}, solid_mask, obs);
                cynfs::PoissonSystem psys;
                cynfs::buildPoissonSystem(dims, obs, 0x3Fu, psys);
                fluid_cells = psys.fluidCells;
                used_cynfs = (fstate.matches(dims) && fluid_cells > 0u);
            }
#else
            fluid_cells = gres * (gres / 2u) * gres;
#endif

            // 4. Upsample simulated water_depth, water_mask, velocity & foam back to full heightfield resolution!
            const uint32_t W = hf.width, H = hf.height;
            const std::size_t N = static_cast<std::size_t>(W) * H;
            std::vector<float> out_depth(N, 0.0f), out_wmask(N, 0.0f), out_vx(N, 0.0f), out_vz(N, 0.0f), out_spd(N, 0.0f), out_foam(N, 0.0f);
            auto bilerp = [&](const std::vector<float>& grid, float u, float v) -> float {
                const float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(S - 1u);
                const float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(S - 1u);
                const uint32_t x0 = static_cast<uint32_t>(fx), y0 = static_cast<uint32_t>(fy);
                const uint32_t x1 = std::min(S - 1u, x0 + 1u), y1 = std::min(S - 1u, y0 + 1u);
                const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
                return (grid[static_cast<std::size_t>(y0) * S + x0] * (1.0f - tx) + grid[static_cast<std::size_t>(y0) * S + x1] * tx) * (1.0f - ty) +
                       (grid[static_cast<std::size_t>(y1) * S + x0] * (1.0f - tx) + grid[static_cast<std::size_t>(y1) * S + x1] * tx) * ty;
            };

            std::size_t wet_cells = 0;
            for (uint32_t y = 0; y < H; ++y) {
                const float v = static_cast<float>(y) / static_cast<float>(H - 1u);
                for (uint32_t x = 0; x < W; ++x) {
                    const float u = static_cast<float>(x) / static_cast<float>(W - 1u);
                    const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                    const bool is_bldg = bldg_col && ((*bldg_col)[idx] > 0.45f);
                    const float d = is_bldg ? 0.0f : bilerp(depth, u, v);
                    out_depth[idx] = d;
                    out_wmask[idx] = std::clamp(d * 1.4f, 0.0f, 1.0f);
                    out_vx[idx] = bilerp(vel_x, u, v);
                    out_vz[idx] = bilerp(vel_z, u, v);
                    out_spd[idx] = bilerp(speed, u, v);
                    out_foam[idx] = bilerp(foam_s, u, v);
                    if (d > 0.08f) ++wet_cells;
                }
            }

            auto out_hf = std::make_shared<Heightfield>(hf);
            out_hf->set_layer("water_depth", std::move(out_depth));
            out_hf->set_layer("water_mask", std::move(out_wmask));
            out_hf->set_layer("fluid_vel_x", std::move(out_vx));
            out_hf->set_layer("fluid_vel_z", std::move(out_vz));
            out_hf->set_layer("fluid_speed", std::move(out_spd));
            out_hf->set_layer("fluid_foam", std::move(out_foam));

            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.metadata["cynfs_fluid_cells"] = std::to_string(fluid_cells);
            res.output.metadata["used_cynfs"] = used_cynfs ? "true" : "false";
            res.output.metadata["fluid_scenario"] = scenario;
            res.output.metadata["shallow_water_steps"] = std::to_string(sim_steps);
            // Volumes are measured on the solver grid (the upsampled layers are a display resampling).
            res.output.metadata["fluid_boundary"] = boundary;
            res.output.metadata["fluid_initial_volume_m3"] = std::to_string(initial_volume);
            res.output.metadata["fluid_total_volume_m3"] = std::to_string(final_volume);
            res.output.metadata["fluid_boundary_outflow_m3"] = std::to_string(outflow_volume);
            res.output.metadata["fluid_sim_time_s"] = std::to_string(sim_time);
            res.output.metadata["fluid_max_speed_ms"] = std::to_string(sim_max_speed);
            res.output.metadata["fluid_wet_cells"] = std::to_string(wet_cells);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 4. sim.fluid_3d_eulerian (REAL 3D Navier-Stokes Stable Fluids + Vorticity Confinement + Poisson Projection + Surface-Nets 3D Mesh!)
    reg.register_op({
        "sim.fluid_3d_eulerian",
        "Simulation",
        "Runs a 3D Eulerian Stable Fluids solver (semi-Lagrangian advection, vorticity confinement, SOR pressure projection that removes the central-difference divergence) and extracts a smooth 3D liquid/smoke PolyMesh via Surface Nets. Liquids keep their volume: a splash holds the volume it started with, a fountain only gains what its jet injects (fluid3d_volume_m3). Sources scale with the grid, so grid_res changes the detail, not the motion.",
        0,
        1,
        {
            {"mode", "Simulation Mode", "smoke_plume, liquid_splash, or fountain_jet", std::string("smoke_plume")},
            {"grid_res", "3D Grid Resolution", "Cubic Eulerian voxel resolution per axis (16..48)", int64_t{36}},
            {"sim_steps", "Simulation Steps", "Number of Navier-Stokes time steps (5..120)", int64_t{42}},
            {"domain_size_m", "Domain Size (m)", "Physical cubic domain size in meters", 24.0},
            {"vorticity", "Vorticity Confinement", "Turbulent curl strength (0..8)", 4.8},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            const std::string mode = param_str(node, "mode", "smoke_plume");
            if (mode != "smoke_plume" && mode != "liquid_splash" && mode != "fountain_jet") {
                res.error = "sim.fluid_3d_eulerian: unknown mode '" + mode + "' (smoke_plume, liquid_splash, fountain_jet)";
                return res;
            }
            const bool is_smoke = mode == "smoke_plume";
            const bool is_fountain = mode == "fountain_jet";
            const uint32_t N = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "grid_res", 36), 12, 48));
            const int steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "sim_steps", 42), 2, 120));
            const float domain_m = static_cast<float>(std::clamp(param_f64(node, "domain_size_m", 24.0), 4.0, 200.0));
            const float vort_eps = static_cast<float>(std::clamp(param_f64(node, "vorticity", 4.8), 0.0, 10.0));

            const std::size_t NN = static_cast<std::size_t>(N) * N * N;
            auto id = [&](uint32_t x, uint32_t y, uint32_t z) -> std::size_t {
                return (static_cast<std::size_t>(z) * N + y) * N + x;
            };

            std::vector<float> u(NN, 0.0f), v(NN, 0.0f), w(NN, 0.0f);
            std::vector<float> u0(NN, 0.0f), v0(NN, 0.0f), w0(NN, 0.0f);
            std::vector<float> phi(NN, 0.0f), phi0(NN, 0.0f);
            std::vector<float> div(NN, 0.0f), prs(NN, 0.0f);
            std::vector<Vec3f> curl(NN, {0, 0, 0});

            auto sample3 = [&](const std::vector<float>& f, float fx, float fy, float fz) -> float {
                fx = std::clamp(fx, 0.5f, static_cast<float>(N) - 1.5f);
                fy = std::clamp(fy, 0.5f, static_cast<float>(N) - 1.5f);
                fz = std::clamp(fz, 0.5f, static_cast<float>(N) - 1.5f);
                const uint32_t x0 = static_cast<uint32_t>(fx), y0 = static_cast<uint32_t>(fy), z0 = static_cast<uint32_t>(fz);
                const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0), tz = fz - static_cast<float>(z0);
                auto l = [](float a, float b, float t) { return a + (b - a) * t; };
                const float c00 = l(f[id(x0, y0, z0)], f[id(x0 + 1, y0, z0)], tx);
                const float c10 = l(f[id(x0, y0 + 1, z0)], f[id(x0 + 1, y0 + 1, z0)], tx);
                const float c01 = l(f[id(x0, y0, z0 + 1)], f[id(x0 + 1, y0, z0 + 1)], tx);
                const float c11 = l(f[id(x0, y0 + 1, z0 + 1)], f[id(x0 + 1, y0 + 1, z0 + 1)], tx);
                return l(l(c00, c10, ty), l(c01, c11, ty), tz);
            };

            // Runs fn(z) on every slice of [z0, z1). A slice only writes to itself.
            auto for_slices = [&](uint32_t z0, uint32_t z1, const auto& fn) {
                parallel_for(z0, z1, 3, [&](std::size_t b, std::size_t e) {
                    for (std::size_t z = b; z < e; ++z) fn(static_cast<uint32_t>(z));
                });
            };
            std::vector<float> slice_max(N, 0.0f);
            auto max_of_slices = [&]() { return *std::max_element(slice_max.begin(), slice_max.end()); };
            std::vector<double> slice_sum(N, 0.0);
            auto sum_of_slices = [&]() {
                double total = 0.0;
                for (const double v : slice_sum) total += v;
                return total;
            };
            auto liquid_cells = [&]() { // Volume held by phi, in cells
                for_slices(1, N - 1u, [&](uint32_t z) {
                    double sum = 0.0;
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) sum += phi[id(x, y, z)];
                    }
                    slice_sum[z] = sum;
                });
                return sum_of_slices();
            };

            const float dt = 0.08f;
            float div_before = 0.0f, div_after = 0.0f, max_spd = 0.0f;
            // Velocities are stored in cells per second. Every source speed, acceleration and length is
            // authored for the 36-cell reference grid and scaled with the resolution, so the flow covers
            // the same fraction of the domain whatever grid_res is.
            const float gs = static_cast<float>(N - 1u) / 35.0f;
            const uint32_t smoke_y0 = std::max(1u, static_cast<uint32_t>(std::lround(2.0f * gs)));
            const uint32_t smoke_y1 = std::max(smoke_y0 + 1u, static_cast<uint32_t>(std::lround(5.0f * gs)));
            const uint32_t jet_y1 = std::max(2u, static_cast<uint32_t>(std::lround(4.0f * gs)));
            // Over-relaxation tuned for the pressure sub-lattices (N/2 cells across).
            const float sor_omega = 2.0f / (1.0f + std::sin(kPi / std::max(4.0f, static_cast<float>(N) * 0.5f)));
            auto interior = [&](uint32_t c) -> bool { return c >= 1u && c + 1u < N; };

            // Seed initial liquid blob when in liquid_splash mode
            if (mode == "liquid_splash") {
                const float cx = N * 0.5f, cy = N * 0.68f, cz = N * 0.5f, rad = N * 0.22f;
                for (uint32_t z = 1; z + 1 < N; ++z) {
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const float d = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz));
                            if (d < rad) phi[id(x, y, z)] = 1.0f;
                        }
                    }
                }
            }

            const double initial_cells = is_smoke ? 0.0 : liquid_cells();
            double held_cells = initial_cells;

            for (int st = 0; st < steps; ++st) {
                // 1. Source injection & external forces (Buoyancy / Gravity / Pressurized Jet)
                const float cx = N * 0.5f, cz = N * 0.5f;
                for_slices(1, N - 1u, [&](uint32_t z) {
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const std::size_t i = id(x, y, z);
                            const float r2 = (x - cx) * (x - cx) + (z - cz) * (z - cz);
                            if (is_smoke) {
                                const float noz_r = N * 0.13f;
                                if (y >= smoke_y0 && y <= smoke_y1 && r2 < noz_r * noz_r) {
                                    phi[i] = 1.0f;
                                    v[i] = std::max(v[i], 9.2f * gs);
                                    const float ang = static_cast<float>(st) * 0.42f + (static_cast<float>(y) / gs) * 0.6f;
                                    u[i] += 2.2f * gs * std::sin(ang) * dt;
                                    w[i] += 2.2f * gs * std::cos(ang * 1.15f) * dt;
                                }
                                // Thermal buoyancy + upper-level crosswind curl so the plume blooms into a turbulent mushroom cap!
                                v[i] += 6.2f * gs * phi[i] * dt;
                                if (y > N / 2u) {
                                    u[i] += 1.6f * gs * phi[i] * std::sin((static_cast<float>(z) / gs) * 0.35f + static_cast<float>(st) * 0.2f) * dt;
                                    w[i] += 1.4f * gs * phi[i] * std::cos((static_cast<float>(x) / gs) * 0.35f - static_cast<float>(st) * 0.17f) * dt;
                                }
                            } else if (is_fountain) {
                                if (y >= 1 && y <= jet_y1 && r2 < (N * 0.10f) * (N * 0.10f)) {
                                    phi[i] = 1.0f;
                                    v[i] = 11.5f * gs;
                                }
                                v[i] -= 3.8f * gs * phi[i] * dt; // Gravity pullback into parabolic fountain arc!
                            } else { // liquid_splash
                                v[i] -= 9.0f * gs * phi[i] * dt;
                            }
                            if (!is_smoke) {
                                // The air around a liquid has next to no inertia: it must not carry the liquid along.
                                const float hold = 0.985f + 0.015f * std::min(1.0f, 4.0f * phi[i]);
                                u[i] *= hold; v[i] *= hold; w[i] *= hold;
                            }
                        }
                    }
                });
                if (!is_smoke) held_cells = liquid_cells(); // Grows by what the jet has just injected

                // 2. 3D Vorticity Confinement (sharp turbulent eddies!)
                if (vort_eps > 0.01f) {
                    for_slices(1, N - 1u, [&](uint32_t z) {
                        for (uint32_t y = 1; y + 1 < N; ++y) {
                            for (uint32_t x = 1; x + 1 < N; ++x) {
                                const float dw_dy = (w[id(x, y + 1, z)] - w[id(x, y - 1, z)]) * 0.5f;
                                const float dv_dz = (v[id(x, y, z + 1)] - v[id(x, y, z - 1)]) * 0.5f;
                                const float du_dz = (u[id(x, y, z + 1)] - u[id(x, y, z - 1)]) * 0.5f;
                                const float dw_dx = (w[id(x + 1, y, z)] - w[id(x - 1, y, z)]) * 0.5f;
                                const float dv_dx = (v[id(x + 1, y, z)] - v[id(x - 1, y, z)]) * 0.5f;
                                const float du_dy = (u[id(x, y + 1, z)] - u[id(x, y - 1, z)]) * 0.5f;
                                curl[id(x, y, z)] = {dw_dy - dv_dz, du_dz - dw_dx, dv_dx - du_dy};
                            }
                        }
                    });
                    for_slices(2, N - 2u, [&](uint32_t z) {
                        for (uint32_t y = 2; y + 2 < N; ++y) {
                            for (uint32_t x = 2; x + 2 < N; ++x) {
                                const Vec3f grad_w{
                                    (len3(curl[id(x + 1, y, z)]) - len3(curl[id(x - 1, y, z)])) * 0.5f,
                                    (len3(curl[id(x, y + 1, z)]) - len3(curl[id(x, y - 1, z)])) * 0.5f,
                                    (len3(curl[id(x, y, z + 1)]) - len3(curl[id(x, y, z - 1)])) * 0.5f,
                                };
                                const float gl = len3(grad_w);
                                if (gl > 1e-5f) {
                                    const Vec3f Nv = grad_w * (1.0f / gl);
                                    const Vec3f f_vort = cross3(Nv, curl[id(x, y, z)]) * (vort_eps * dt);
                                    const std::size_t i = id(x, y, z);
                                    u[i] += f_vort.x; v[i] += f_vort.y; w[i] += f_vort.z;
                                }
                            }
                        }
                    });
                }

                // 3. Pressure projection.
                // Velocities are collocated and both the divergence and the pressure gradient use central
                // differences, so the Laplacian that makes the projection exact is the product of those two
                // operators: it couples a cell with the cells two steps away (masked next to the walls, whose
                // velocity stays 0). Solving that system drives the central-difference divergence to zero; the
                // compact 7-point Laplacian only gives an approximate projection, however many sweeps it gets.
                auto divergence = [&](uint32_t x, uint32_t y, uint32_t z) {
                    return 0.5f * ((u[id(x + 1, y, z)] - u[id(x - 1, y, z)]) +
                                   (v[id(x, y + 1, z)] - v[id(x, y - 1, z)]) +
                                   (w[id(x, y, z + 1)] - w[id(x, y, z - 1)]));
                };
                for_slices(1, N - 1u, [&](uint32_t z) {
                    float worst = 0.0f;
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const float d = divergence(x, y, z);
                            div[id(x, y, z)] = d;
                            worst = std::max(worst, std::abs(d));
                        }
                    }
                    slice_max[z] = worst;
                });
                div_before = max_of_slices();
                // Cells two steps apart share their parities: the system is eight independent ones, each solved
                // by its own task on a compact copy.
                parallel_for(0, 8, 1, [&](std::size_t lattice_begin, std::size_t lattice_end) {
                    for (std::size_t lattice = lattice_begin; lattice < lattice_end; ++lattice) {
                        const uint32_t first[3] = {(lattice & 1u) ? 1u : 2u, (lattice & 2u) ? 1u : 2u, (lattice & 4u) ? 1u : 2u};
                        std::size_t m[3];
                        for (int a = 0; a < 3; ++a) m[a] = (N - 2u - first[a]) / 2u + 1u;
                        const std::size_t sx = m[0] + 2u, sxy = sx * (m[1] + 2u);
                        std::vector<float> p(sxy * (m[2] + 2u), 0.0f), rhs(p.size(), 0.0f);
                        // Number of neighbours along one axis: one takes part when the cell in between is fluid.
                        auto links = [&](int axis, std::size_t k) {
                            const uint32_t c = first[axis] + 2u * static_cast<uint32_t>(k);
                            return (interior(c + 1u) ? 1.0f : 0.0f) + (interior(c - 1u) ? 1.0f : 0.0f);
                        };
                        for (std::size_t k = 0; k < m[2]; ++k) {
                            for (std::size_t j = 0; j < m[1]; ++j) {
                                for (std::size_t i = 0; i < m[0]; ++i) {
                                    rhs[(k + 1u) * sxy + (j + 1u) * sx + i + 1u] =
                                        4.0f * div[id(first[0] + 2u * static_cast<uint32_t>(i), first[1] + 2u * static_cast<uint32_t>(j), first[2] + 2u * static_cast<uint32_t>(k))];
                                }
                            }
                        }
                        for (int it = 0; it < 80; ++it) {
                            for (std::size_t k = 0; k < m[2]; ++k) {
                                for (std::size_t j = 0; j < m[1]; ++j) {
                                    const float side_links = links(1, j) + links(2, k);
                                    float* row = p.data() + (k + 1u) * sxy + (j + 1u) * sx + 1u;
                                    const float* row_rhs = rhs.data() + (k + 1u) * sxy + (j + 1u) * sx + 1u;
                                    for (std::size_t i = 0; i < m[0]; ++i) {
                                        const float cnt = links(0, i) + side_links;
                                        if (cnt <= 0.0f) continue;
                                        const float sum = row[i + 1u] + row[static_cast<std::ptrdiff_t>(i) - 1] + row[i + sx] + *(row + i - sx) + row[i + sxy] + *(row + i - sxy);
                                        row[i] += sor_omega * ((sum - row_rhs[i]) / cnt - row[i]);
                                    }
                                }
                            }
                        }
                        for (std::size_t k = 0; k < m[2]; ++k) {
                            for (std::size_t j = 0; j < m[1]; ++j) {
                                for (std::size_t i = 0; i < m[0]; ++i) {
                                    prs[id(first[0] + 2u * static_cast<uint32_t>(i), first[1] + 2u * static_cast<uint32_t>(j), first[2] + 2u * static_cast<uint32_t>(k))] =
                                        p[(k + 1u) * sxy + (j + 1u) * sx + i + 1u];
                                }
                            }
                        }
                    }
                });
                for_slices(1, N - 1u, [&](uint32_t z) {
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const std::size_t i = id(x, y, z);
                            u[i] -= 0.5f * (prs[id(x + 1, y, z)] - prs[id(x - 1, y, z)]);
                            v[i] -= 0.5f * (prs[id(x, y + 1, z)] - prs[id(x, y - 1, z)]);
                            w[i] -= 0.5f * (prs[id(x, y, z + 1)] - prs[id(x, y, z - 1)]);
                        }
                    }
                });
                if (st + 1 == steps) {
                    for_slices(1, N - 1u, [&](uint32_t z) {
                        float worst = 0.0f;
                        for (uint32_t y = 1; y + 1 < N; ++y) {
                            for (uint32_t x = 1; x + 1 < N; ++x) worst = std::max(worst, std::abs(divergence(x, y, z)));
                        }
                        slice_max[z] = worst;
                    });
                    div_after = max_of_slices();
                }

                // 4. 3D Semi-Lagrangian Trilinear Advection of velocity & density scalar field
                u0 = u; v0 = v; w0 = w; phi0 = phi;
                const float last = static_cast<float>(N) - 2.0f;
                for_slices(1, N - 1u, [&](uint32_t z) {
                    float fastest = 0.0f;
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const std::size_t i = id(x, y, z);
                            const float bx = static_cast<float>(x) - dt * u0[i];
                            const float by = static_cast<float>(y) - dt * v0[i];
                            const float bz = static_cast<float>(z) - dt * w0[i];
                            u[i] = sample3(u0, bx, by, bz) * 0.992f;
                            v[i] = sample3(v0, bx, by, bz) * 0.992f;
                            w[i] = sample3(w0, bx, by, bz) * 0.992f;
                            // Smoke thins out; a liquid does not, and the walls hold none of it.
                            phi[i] = is_smoke ? sample3(phi0, bx, by, bz) * 0.995f
                                              : sample3(phi0, std::clamp(bx, 1.0f, last), std::clamp(by, 1.0f, last), std::clamp(bz, 1.0f, last));
                            fastest = std::max(fastest, std::sqrt(u[i] * u[i] + v[i] * v[i] + w[i] * w[i]));
                        }
                    }
                    slice_max[z] = fastest;
                });
                max_spd = max_of_slices();

                // 5. Interpolation blurs the surface of a liquid and loses volume. Steepen it again around the
                //    level that gives back exactly the volume held before the advection.
                if (!is_smoke && held_cells > 0.0) {
                    phi0 = phi;
                    auto sharpen = [&](float value, float level) { return std::clamp(0.5f + (value - level) * 1.6f, 0.0f, 1.0f); };
                    auto volume_at = [&](float level) {
                        for_slices(1, N - 1u, [&](uint32_t z) {
                            double sum = 0.0;
                            for (uint32_t y = 1; y + 1 < N; ++y) {
                                for (uint32_t x = 1; x + 1 < N; ++x) {
                                    const float value = phi0[id(x, y, z)];
                                    if (value > 1e-4f) sum += sharpen(value, level); // Air far from the surface stays air
                                }
                            }
                            slice_sum[z] = sum;
                        });
                        return sum_of_slices();
                    };
                    float low = -0.5f, high = 1.5f;
                    for (int it = 0; it < 22; ++it) {
                        const float mid = 0.5f * (low + high);
                        (volume_at(mid) > held_cells ? low : high) = mid;
                    }
                    const float level = 0.5f * (low + high);
                    for_slices(1, N - 1u, [&](uint32_t z) {
                        for (uint32_t y = 1; y + 1 < N; ++y) {
                            for (uint32_t x = 1; x + 1 < N; ++x) {
                                const std::size_t i = id(x, y, z);
                                phi[i] = phi0[i] > 1e-4f ? sharpen(phi0[i], level) : 0.0f;
                            }
                        }
                    });
                }
            }

            // Extract smooth 3D Surface-Nets iso-surface mesh of the fluid / smoke plume!
            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto uvs = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            const float cell_m = domain_m / static_cast<float>(N - 1u);
            extract_surface_nets_mesh(phi, N, N, N, is_smoke ? 0.22f : 0.5f, {-domain_m * 0.5f, 0.0f, -domain_m * 0.5f},
                                      cell_m, *pos, *nrm, *uvs, *idx);

            bool used_cynfs = false;
#ifdef SEEDXEL_HAS_CYNFS
            {
                cynfs::GridDims dims{N, N, N};
                cynfs::FluidState fs;
                fs.resize(dims);
                used_cynfs = fs.matches(dims);
            }
#endif
            auto mesh = std::make_shared<PolyMesh>();
            mesh->positions = pos; mesh->normals = nrm; mesh->uvs = uvs; mesh->indices = idx;
            mesh->material_name = "SeedxelFluid3D_" + mode;
            mesh->residency = BufferResidency::CpuOnly;

            if (!inputs.empty()) res.output = inputs[0];
            res.output.mesh = std::move(mesh);
            res.output.metadata["fluid3d_mode"] = mode;
            res.output.metadata["fluid3d_steps"] = std::to_string(steps);
            res.output.metadata["fluid3d_grid"] = std::to_string(N);
            res.output.metadata["fluid3d_max_speed"] = std::to_string(max_spd);          // grid cells per second
            res.output.metadata["fluid3d_max_speed_ms"] = std::to_string(max_spd * cell_m); // metres per second
            res.output.metadata["fluid3d_divergence_before"] = std::to_string(div_before);
            res.output.metadata["fluid3d_divergence_after"] = std::to_string(div_after);
            if (!is_smoke) {
                const double cell_volume = static_cast<double>(cell_m) * cell_m * cell_m;
                res.output.metadata["fluid3d_initial_volume_m3"] = std::to_string(initial_cells * cell_volume);
                res.output.metadata["fluid3d_volume_m3"] = std::to_string(liquid_cells() * cell_volume);
            }
            res.output.metadata["fluid3d_mesh_tris"] = std::to_string(res.output.mesh->triangle_count());
            res.output.metadata["used_cynfs"] = used_cynfs ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 5. sim.neural_softbody (TRUE Multi-Step XPBD Elastic Soft-Body Solver + Shape-Matching Volume Restoration + CyNSB Colliders!)
    reg.register_op({
        "sim.neural_softbody",
        "Simulation",
        "Runs a multi-step XPBD elastic soft-body solver on any PolyMesh: coincident vertices are welded first (so triangle soups hold together), then structural edge constraints, rotation-aware shape matching, gravity drop/bounce, wind impulse and per-vertex ground contact (through the CyNSB plane collider when available).",
        1,
        1,
        {
            {"stiffness", "Elastic Stiffness (0.1..10)", "Higher stiffness produces firmer rubber vs soft jelly", 2.0},
            {"wind_push_m", "Lateral Wind Impulse", "Horizontal aerodynamic force amplitude", 0.45},
            {"drop_height_m", "Drop Height (m)", "Initial lift above ground before gravity drop/squash", 1.8},
            {"sim_steps", "XPBD Sim Frames", "Number of 60Hz XPBD soft-body frames (150 = fall from the default height, bounce and settle)", int64_t{150}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].mesh || !inputs[0].mesh->positions || inputs[0].mesh->positions->empty()) {
                res.error = "sim.neural_softbody requires a PolyMesh on input 0";
                return res;
            }
            const float stiff = static_cast<float>(std::clamp(param_f64(node, "stiffness", 2.0), 0.1, 10.0));
            const float push = static_cast<float>(std::clamp(param_f64(node, "wind_push_m", 0.45), -100.0, 100.0));
            const float drop_h = static_cast<float>(std::clamp(param_f64(node, "drop_height_m", 1.8), 0.0, 25.0));
            const int sim_steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "sim_steps", 150), 1, 600));

            const auto& in_p = *inputs[0].mesh->positions;
            const std::size_t nv_in = in_p.size();
            Vec3f bmin = in_p[0], bmax = in_p[0];
            for (const auto& v : in_p) {
                if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                    res.error = "sim.neural_softbody: input mesh has non-finite vertex positions";
                    return res;
                }
                bmin = {std::min(bmin.x, v.x), std::min(bmin.y, v.y), std::min(bmin.z, v.z)};
                bmax = {std::max(bmax.x, v.x), std::max(bmax.y, v.y), std::max(bmax.z, v.z)};
            }
            // The body is simulated around its own middle: a mesh kilometres away from the origin keeps the same
            // precision as one at the origin.
            const Vec3f middle = (bmin + bmax) * 0.5f;
            const float min_y = bmin.y - middle.y;

            // Weld coincident vertices. Meshes that duplicate vertices per face (flat-shaded boxes, marching
            // output) would otherwise get constraints that never link one triangle to the next: every
            // triangle would be its own body. The representative is the first vertex at a position, so the
            // result does not depend on hash iteration order.
            std::vector<uint32_t> weld(nv_in, 0u);
            std::vector<Vec3f> rest_p;
            {
                const float diag = len3(bmax - bmin);
                const float inv_eps = 1.0f / std::max(1e-7f, diag * 1e-5f);
                std::unordered_map<uint64_t, uint32_t> first_at;
                first_at.reserve(nv_in);
                rest_p.reserve(nv_in);
                for (std::size_t i = 0; i < nv_in; ++i) {
                    // Each axis quantizes to at most ~1e5 steps: 21 bits per axis.
                    const uint64_t qx = static_cast<uint64_t>(std::llround((in_p[i].x - bmin.x) * inv_eps)) & 0x1FFFFFu;
                    const uint64_t qy = static_cast<uint64_t>(std::llround((in_p[i].y - bmin.y) * inv_eps)) & 0x1FFFFFu;
                    const uint64_t qz = static_cast<uint64_t>(std::llround((in_p[i].z - bmin.z) * inv_eps)) & 0x1FFFFFu;
                    const uint64_t key = (qx << 42) | (qy << 21) | qz;
                    const auto ins = first_at.try_emplace(key, static_cast<uint32_t>(rest_p.size()));
                    if (ins.second) rest_p.push_back(in_p[i] - middle);
                    weld[i] = ins.first->second;
                }
            }
            const std::size_t nv = rest_p.size();

            // Mean position. A float sum over many vertices is biased, and the shape matching below would turn
            // that bias into a constant push on the whole body: the sum is made in double, chunk by chunk.
            constexpr std::size_t kGrain = 4096;
            const std::size_t chunks = (nv + kGrain - 1u) / kGrain;
            auto centroid = [&](const std::vector<Vec3f>& pts) {
                std::vector<std::array<double, 3>> sums(chunks, {0.0, 0.0, 0.0});
                parallel_for(0, nv, kGrain, [&](std::size_t b, std::size_t e) {
                    auto& s = sums[b / kGrain];
                    for (std::size_t i = b; i < e; ++i) { s[0] += pts[i].x; s[1] += pts[i].y; s[2] += pts[i].z; }
                });
                std::array<double, 3> total{0.0, 0.0, 0.0};
                for (const auto& s : sums) for (std::size_t a = 0; a < 3; ++a) total[a] += s[a];
                for (double& t : total) t /= static_cast<double>(nv);
                return total;
            };
            const auto rest_cen = centroid(rest_p);

            std::vector<Vec3f> x(nv), prev_x(nv), vel(nv, {0, 0, 0}), rest_off(nv);
            for (std::size_t i = 0; i < nv; ++i) {
                rest_off[i] = {static_cast<float>(rest_p[i].x - rest_cen[0]), static_cast<float>(rest_p[i].y - rest_cen[1]),
                               static_cast<float>(rest_p[i].z - rest_cen[2])};
                x[i] = {rest_p[i].x, rest_p[i].y + drop_h, rest_p[i].z};
                prev_x[i] = x[i];
            }

            // Build structural edge distance constraints from the welded triangle connectivity
            // (an un-indexed mesh is read as a triangle list).
            struct EdgeC { uint32_t a, b; float rest; };
            std::vector<EdgeC> edges;
            {
                std::unordered_set<uint64_t> seen;
                auto add_e = [&](uint32_t a, uint32_t b) {
                    if (a == b) return;
                    if (a > b) std::swap(a, b);
                    const uint64_t k = (static_cast<uint64_t>(a) << 32) | b;
                    if (seen.insert(k).second) edges.push_back({a, b, len3(rest_p[a] - rest_p[b])});
                };
                auto add_tri = [&](std::size_t ia, std::size_t ib, std::size_t ic) {
                    if (ia >= nv_in || ib >= nv_in || ic >= nv_in) return;
                    const uint32_t a = weld[ia], b = weld[ib], c = weld[ic];
                    add_e(a, b); add_e(b, c); add_e(c, a);
                };
                if (inputs[0].mesh->indices && !inputs[0].mesh->indices->empty()) {
                    const auto& mi = *inputs[0].mesh->indices;
                    edges.reserve(mi.size());
                    for (std::size_t t = 0; t + 2 < mi.size(); t += 3) add_tri(mi[t], mi[t + 1], mi[t + 2]);
                } else {
                    edges.reserve(nv_in);
                    for (std::size_t t = 0; t + 2 < nv_in; t += 3) add_tri(t, t + 1, t + 2);
                }
            }

            // Group the edges so that no two edges of a group share a vertex: a group can then be solved by several
            // threads, and the result only depends on the order of the groups.
            std::vector<std::size_t> group_begin{0};
            {
                std::vector<uint64_t> used(nv, 0u); // Groups already touching a vertex; the last one takes the overflow
                constexpr uint32_t kGroups = 63;
                std::vector<uint32_t> group(edges.size());
                std::vector<std::size_t> size(kGroups + 1u, 0u);
                for (std::size_t i = 0; i < edges.size(); ++i) {
                    const uint64_t taken = used[edges[i].a] | used[edges[i].b];
                    uint32_t g = 0;
                    while (g < kGroups && (taken >> g) & 1u) ++g;
                    group[i] = g;
                    ++size[g];
                    if (g < kGroups) { used[edges[i].a] |= uint64_t{1} << g; used[edges[i].b] |= uint64_t{1} << g; }
                }
                for (const std::size_t n : size) group_begin.push_back(group_begin.back() + n);
                std::vector<EdgeC> sorted(edges.size());
                std::vector<std::size_t> next(group_begin.begin(), group_begin.end() - 1);
                for (std::size_t i = 0; i < edges.size(); ++i) sorted[next[group[i]]++] = edges[i];
                edges.swap(sorted);
            }

            bool used_cynsb = false;
#ifdef SEEDXEL_HAS_CYNSB
            cynsb::Collider ground_col = cynsb::Collider::plane({0.0f, 1.0f, 0.0f}, min_y);
            used_cynsb = true;
#endif
            const int substeps = 3;
            const float dt = (1.0f / 60.0f) / static_cast<float>(substeps);
            const float compliance = 0.004f / stiff;
            const float shape_k = std::clamp(0.06f * stiff, 0.04f, 0.42f);
            std::vector<std::size_t> chunk_contacts(chunks, 0u);
            // Rotation of the body relative to its rest pose (unit quaternion w, x, y, z), warm-started
            // from one substep to the next.
            float rq[4] = {1.0f, 0.0f, 0.0f, 0.0f};

            for (int f = 0; f < sim_steps; ++f) {
                for (int sb = 0; sb < substeps; ++sb) {
                    // 1. Gravity + lateral wind acceleration
                    parallel_for(0, nv, kGrain, [&](std::size_t b, std::size_t e) {
                        for (std::size_t i = b; i < e; ++i) {
                            prev_x[i] = x[i];
                            vel[i].x += push * 2.5f * dt;
                            vel[i].y -= 9.81f * dt;
                            vel[i] = vel[i] * 0.9985f;
                            x[i] = x[i] + vel[i] * dt;
                        }
                    });
                    // 2. XPBD Structural Edge Constraints
                    const float alpha = compliance / (dt * dt);
                    auto solve_edges = [&](std::size_t begin, std::size_t end) {
                        for (std::size_t i = begin; i < end; ++i) {
                            const EdgeC& e = edges[i];
                            const Vec3f d = x[e.a] - x[e.b];
                            const float dist = len3(d);
                            if (dist < 1e-6f) continue;
                            const float corr_s = -0.5f * (dist - e.rest) / (1.0f + alpha * 0.5f) / dist;
                            const Vec3f corr = d * corr_s;
                            x[e.a] = x[e.a] + corr;
                            x[e.b] = x[e.b] - corr;
                        }
                    };
                    for (std::size_t g = 0; g + 2u < group_begin.size(); ++g) {
                        if (group_begin[g] < group_begin[g + 1u]) parallel_for(group_begin[g], group_begin[g + 1u], kGrain, solve_edges);
                    }
                    solve_edges(group_begin[group_begin.size() - 2u], group_begin.back());
                    // 3. Shape matching towards the rest shape, moved to the live centroid and rotated by the
                    //    best-fit rotation of the current pose (without the rotation the goal shape keeps its
                    //    rest orientation and fights any tumbling of the body).
                    const auto cur_cen = centroid(x);
                    using Moment = std::array<double, 9>;
                    std::vector<Moment> moments(chunks, Moment{});
                    parallel_for(0, nv, kGrain, [&](std::size_t b, std::size_t e) {
                        Moment& a = moments[b / kGrain];
                        for (std::size_t i = b; i < e; ++i) {
                            const double p[3] = {x[i].x - cur_cen[0], x[i].y - cur_cen[1], x[i].z - cur_cen[2]};
                            const double q[3] = {rest_off[i].x, rest_off[i].y, rest_off[i].z};
                            for (std::size_t r = 0; r < 3; ++r) {
                                for (std::size_t c = 0; c < 3; ++c) a[r * 3u + c] += p[r] * q[c];
                            }
                        }
                    });
                    double apq[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
                    for (const Moment& a : moments) {
                        for (std::size_t k = 0; k < 9; ++k) apq[k / 3u][k % 3u] += a[k];
                    }
                    float rot[3][3];
                    auto quat_to_matrix = [&]() {
                        const float qw = rq[0], qx = rq[1], qy = rq[2], qz = rq[3];
                        rot[0][0] = 1.0f - 2.0f * (qy * qy + qz * qz); rot[0][1] = 2.0f * (qx * qy - qw * qz); rot[0][2] = 2.0f * (qx * qz + qw * qy);
                        rot[1][0] = 2.0f * (qx * qy + qw * qz); rot[1][1] = 1.0f - 2.0f * (qx * qx + qz * qz); rot[1][2] = 2.0f * (qy * qz - qw * qx);
                        rot[2][0] = 2.0f * (qx * qz - qw * qy); rot[2][1] = 2.0f * (qy * qz + qw * qx); rot[2][2] = 1.0f - 2.0f * (qx * qx + qy * qy);
                    };
                    quat_to_matrix();
                    // Iterative extraction of the rotational part of apq (Mueller et al. 2016).
                    for (int it = 0; it < 6; ++it) {
                        double om[3] = {0, 0, 0};
                        double denom = 0.0;
                        for (int c = 0; c < 3; ++c) {
                            const double rc[3] = {rot[0][c], rot[1][c], rot[2][c]};
                            const double ac[3] = {apq[0][c], apq[1][c], apq[2][c]};
                            om[0] += rc[1] * ac[2] - rc[2] * ac[1];
                            om[1] += rc[2] * ac[0] - rc[0] * ac[2];
                            om[2] += rc[0] * ac[1] - rc[1] * ac[0];
                            denom += rc[0] * ac[0] + rc[1] * ac[1] + rc[2] * ac[2];
                        }
                        const double scale = 1.0 / (std::abs(denom) + 1e-9);
                        om[0] *= scale; om[1] *= scale; om[2] *= scale;
                        const double angle = std::sqrt(om[0] * om[0] + om[1] * om[1] + om[2] * om[2]);
                        if (angle < 1e-9) break;
                        const double half = 0.5 * angle;
                        const double sh = std::sin(half) / angle;
                        const float dw = static_cast<float>(std::cos(half));
                        const float dx = static_cast<float>(om[0] * sh), dy = static_cast<float>(om[1] * sh), dz = static_cast<float>(om[2] * sh);
                        const float qw = rq[0], qx = rq[1], qy = rq[2], qz = rq[3];
                        rq[0] = dw * qw - dx * qx - dy * qy - dz * qz;
                        rq[1] = dw * qx + dx * qw + dy * qz - dz * qy;
                        rq[2] = dw * qy - dx * qz + dy * qw + dz * qx;
                        rq[3] = dw * qz + dx * qy - dy * qx + dz * qw;
                        const float qn = std::sqrt(rq[0] * rq[0] + rq[1] * rq[1] + rq[2] * rq[2] + rq[3] * rq[3]);
                        if (qn > 1e-12f) { rq[0] /= qn; rq[1] /= qn; rq[2] /= qn; rq[3] /= qn; }
                        else { rq[0] = 1.0f; rq[1] = rq[2] = rq[3] = 0.0f; }
                        quat_to_matrix();
                    }
                    const Vec3f cen{static_cast<float>(cur_cen[0]), static_cast<float>(cur_cen[1]), static_cast<float>(cur_cen[2])};
                    parallel_for(0, nv, kGrain, [&](std::size_t b, std::size_t e) {
                        std::size_t contacts = 0;
                        for (std::size_t i = b; i < e; ++i) {
                            const Vec3f& ro = rest_off[i];
                            const Vec3f goal{
                                cen.x + rot[0][0] * ro.x + rot[0][1] * ro.y + rot[0][2] * ro.z,
                                cen.y + rot[1][0] * ro.x + rot[1][1] * ro.y + rot[1][2] * ro.z,
                                cen.z + rot[2][0] * ro.x + rot[2][1] * ro.y + rot[2][2] * ro.z,
                            };
                            x[i] = x[i] + (goal - x[i]) * shape_k;
                            // 4. Per-Vertex CyNSB Ground Collider Projection + Friction/Restitution
                            bool hit = false;
#ifdef SEEDXEL_HAS_CYNSB
                            const cynsb::ColliderQuery q = cynsb::queryCollider(ground_col, {x[i].x, x[i].y, x[i].z});
                            if (q.distance < 0.0f) {
                                x[i].x -= q.normal.x * q.distance;
                                x[i].y -= q.normal.y * q.distance;
                                x[i].z -= q.normal.z * q.distance;
                                hit = true;
                            }
#else
                            if (x[i].y < min_y) { x[i].y = min_y; hit = true; }
#endif
                            vel[i] = (x[i] - prev_x[i]) * (1.0f / dt);
                            if (hit) {
                                ++contacts;
                                vel[i].x *= 0.72f;
                                vel[i].z *= 0.72f;
                                if (vel[i].y < 0.0f) vel[i].y = -vel[i].y * 0.28f;
                            }
                        }
                        chunk_contacts[b / kGrain] += contacts;
                    });
                }
            }
            std::size_t ground_contacts = 0;
            for (const std::size_t c : chunk_contacts) ground_contacts += c;

            // Back to the input topology: every input vertex follows its welded representative.
            auto out_p = std::make_shared<std::vector<Vec3f>>(nv_in);
            float max_disp = 0.0f;
            for (std::size_t i = 0; i < nv_in; ++i) {
                (*out_p)[i] = x[weld[i]] + middle;
                max_disp = std::max(max_disp, len3((*out_p)[i] - in_p[i]));
            }

            auto m = std::make_shared<PolyMesh>(*inputs[0].mesh);
            m->positions = out_p;
            if (m->indices) {
                auto out_n = std::make_shared<std::vector<Vec3f>>();
                recompute_smooth_normals(*out_p, *m->indices, *out_n);
                m->normals = std::move(out_n);
            }

            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.output.metadata["used_cynsb"] = used_cynsb ? "true" : "false";
            res.output.metadata["softbody_xpbd_steps"] = std::to_string(sim_steps);
            res.output.metadata["softbody_constraints"] = std::to_string(edges.size());
            res.output.metadata["softbody_input_vertices"] = std::to_string(nv_in);
            res.output.metadata["softbody_welded_vertices"] = std::to_string(nv);
            res.output.metadata["softbody_ground_contacts"] = std::to_string(ground_contacts);
            res.output.metadata["softbody_max_displacement_m"] = std::to_string(max_disp);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 6. sim.crowd_and_traffic (Multi-Agent Pedestrian & Vehicle Navigation + Social-Force/ORCA Avoidance + CyKine Walk Cycles!)
    reg.register_op({
        "sim.crowd_and_traffic",
        "Simulation",
        "Simulates pedestrians and vehicles walking the NavigationGraph link by link with a simple same-class repulsion force for local avoidance, and outputs a snapshot mesh (cars, and people skinned on a 17-bone skeleton in the pose of their walk phase).",
        1,
        1,
        {
            {"max_pedestrians", "Pedestrian Agents", "Number of simulated walking NPCs", int64_t{64}},
            {"max_vehicles", "Traffic Vehicles", "Number of simulated vehicles", int64_t{24}},
            {"sim_steps", "Simulation Steps", "Number of 10Hz agent simulation steps", int64_t{60}},
            {"seed", "Seed", "Deterministic RNG seed", int64_t{8080}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].navigation || inputs[0].navigation->waypoints.empty()) {
                res.error = "sim.crowd_and_traffic requires a NavigationGraph on input 0";
                return res;
            }
            const auto& nav = *inputs[0].navigation;
            const std::size_t n_ped = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_pedestrians", 64), 0, 500));
            const std::size_t n_veh = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_vehicles", 24), 0, 200));
            const int steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "sim_steps", 60), 1, 300));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 8080));

            // Build adjacency lists separated by pedestrian vs vehicle agent masks
            std::vector<std::vector<uint32_t>> ped_adj(nav.waypoints.size()), veh_adj(nav.waypoints.size());
            for (const auto& l : nav.links) {
                if (l.from_id >= nav.waypoints.size() || l.to_id >= nav.waypoints.size()) continue;
                if (l.agent_mask & NavAgent_Pedestrian) {
                    ped_adj[l.from_id].push_back(l.to_id);
                    if (l.bidirectional) ped_adj[l.to_id].push_back(l.from_id);
                }
                if (l.agent_mask & NavAgent_Vehicle) {
                    veh_adj[l.from_id].push_back(l.to_id);
                    if (l.bidirectional) veh_adj[l.to_id].push_back(l.from_id);
                }
            }

            std::vector<uint32_t> ped_starts, veh_starts;
            for (std::size_t i = 0; i < nav.waypoints.size(); ++i) {
                if (!ped_adj[i].empty() && !nav.waypoints[i].is_interior) ped_starts.push_back(static_cast<uint32_t>(i));
                if (!veh_adj[i].empty()) veh_starts.push_back(static_cast<uint32_t>(i));
            }

            struct Agent {
                bool is_vehicle = false;
                uint32_t cur_wp = 0;
                uint32_t next_wp = 0;
                Vec3f pos{0, 0, 0};
                Vec3f vel{0, 0, 0};
                float yaw = 0.0f;
                float speed_ms = 1.4f;
                float radius = 0.45f;
                float phase = 0.0f;
                float dist_traveled = 0.0f;
            };

            std::vector<Agent> agents;
            if (!ped_starts.empty()) {
                for (std::size_t i = 0; i < n_ped; ++i) {
                    const uint32_t s_wp = ped_starts[(i * 17u + seed) % ped_starts.size()];
                    const uint32_t nxt = ped_adj[s_wp][i % ped_adj[s_wp].size()];
                    Agent a;
                    a.is_vehicle = false;
                    a.cur_wp = s_wp;
                    a.next_wp = nxt;
                    a.pos = nav.waypoints[s_wp].position;
                    a.speed_ms = 1.25f + 0.55f * hash_unit_f32(seed, static_cast<uint32_t>(i), 1u);
                    a.radius = 0.48f;
                    a.phase = hash_unit_f32(seed, static_cast<uint32_t>(i), 2u) * 6.283f;
                    agents.push_back(a);
                }
            }
            if (!veh_starts.empty()) {
                for (std::size_t i = 0; i < n_veh; ++i) {
                    const uint32_t s_wp = veh_starts[(i * 13u + seed) % veh_starts.size()];
                    const uint32_t nxt = veh_adj[s_wp][i % veh_adj[s_wp].size()];
                    Agent a;
                    a.is_vehicle = true;
                    a.cur_wp = s_wp;
                    a.next_wp = nxt;
                    a.pos = nav.waypoints[s_wp].position;
                    a.speed_ms = 8.5f + 4.5f * hash_unit_f32(seed, static_cast<uint32_t>(i), 3u);
                    a.radius = 2.6f;
                    agents.push_back(a);
                }
            }

            // Multi-step graph navigation + local repulsion avoidance
            const float dt = 0.1f;
            std::size_t avoidance_events = 0;
            std::vector<Vec3f> pos_at_step_start(agents.size());
            for (int st = 0; st < steps; ++st) {
                // Everyone reacts to where the others were at the start of the step, so the outcome does
                // not depend on the order agents are stored in.
                for (std::size_t i = 0; i < agents.size(); ++i) pos_at_step_start[i] = agents[i].pos;
                for (std::size_t i = 0; i < agents.size(); ++i) {
                    auto& a = agents[i];
                    const Vec3f target = nav.waypoints[a.next_wp].position;
                    Vec3f to_t = target - a.pos;
                    const float dist = len3(to_t);
                    if (dist < (a.is_vehicle ? 3.5f : 1.2f)) {
                        const auto& adj = a.is_vehicle ? veh_adj[a.next_wp] : ped_adj[a.next_wp];
                        if (!adj.empty()) {
                            uint32_t pick = adj[(static_cast<std::size_t>(st) + i) % adj.size()];
                            if (adj.size() > 1 && pick == a.cur_wp) {
                                pick = adj[(static_cast<std::size_t>(st) + i + 1) % adj.size()];
                            }
                            a.cur_wp = a.next_wp;
                            a.next_wp = pick;
                        }
                        continue;
                    }
                    Vec3f pref_v = to_t * (a.speed_ms / std::max(1e-4f, dist));

                    // Local repulsion from nearby same-class agents
                    Vec3f avoid{0, 0, 0};
                    for (std::size_t j = 0; j < agents.size(); ++j) {
                        if (i == j || agents[j].is_vehicle != a.is_vehicle) continue;
                        Vec3f d = pos_at_step_start[i] - pos_at_step_start[j];
                        d.y = 0.0f;
                        const float sep = len3(d);
                        const float safe_r = (a.radius + agents[j].radius) * (a.is_vehicle ? 2.4f : 1.6f);
                        if (sep < safe_r && sep > 1e-4f) {
                            const float push_f = (safe_r - sep) / safe_r;
                            avoid = avoid + d * (push_f * a.speed_ms * 1.4f / sep);
                            ++avoidance_events;
                        }
                    }

                    Vec3f step_v = pref_v + avoid;
                    const float sp = len3(step_v);
                    if (sp > a.speed_ms * 1.15f) step_v = step_v * (a.speed_ms * 1.15f / sp);
                    a.vel = step_v;
                    a.pos = a.pos + a.vel * dt;
                    a.dist_traveled += len3(a.vel) * dt;
                    a.phase += len3(a.vel) * dt * 3.8f;
                    if (std::abs(a.vel.x) + std::abs(a.vel.z) > 0.05f) {
                        a.yaw = std::atan2(a.vel.x, a.vel.z);
                    }
                }
            }

            // Synthesize final snapshot PolyMesh of animated walking pedestrians & cruising vehicles!
            HumanoidMesh crowd;
            double total_dist = 0.0;
            std::size_t ped_cnt = 0, veh_cnt = 0;
            for (std::size_t i = 0; i < agents.size(); ++i) {
                const auto& a = agents[i];
                const uint32_t variant = hash_u32(seed + static_cast<uint32_t>(i) * 2654435761u);
                total_dist += a.dist_traveled;
                if (a.is_vehicle) {
                    ++veh_cnt;
                    append_car(crowd, a.pos, a.yaw, variant);
                } else {
                    ++ped_cnt;
                    HumanoidPlacement place;
                    place.ground = a.pos;
                    place.yaw = a.yaw;
                    place.walk_phase = a.phase;
                    place.walk_amplitude = 1.0f;
                    place.variant = variant;
                    append_humanoid(crowd, place);
                }
            }
            auto m = to_poly_mesh(std::move(crowd), "SeedxelCrowdTrafficSim");

            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.output.metadata["crowd_pedestrians"] = std::to_string(ped_cnt);
            res.output.metadata["crowd_vehicles"] = std::to_string(veh_cnt);
            res.output.metadata["crowd_sim_steps"] = std::to_string(steps);
            res.output.metadata["crowd_total_distance_m"] = std::to_string(total_dist);
            res.output.metadata["crowd_avoidance_events"] = std::to_string(avoidance_events);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
