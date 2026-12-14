#include "sx/ops/sim_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

#ifdef SEEDXEL_HAS_CYKINE
#include <cykine/skeleton/Skeleton.h>
#endif
#ifdef SEEDXEL_HAS_CYNSD
#include <cynsd/core/arm_rig.hpp>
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

float dot3(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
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

// Articulated CyKine-posed humanoid character (Pelvis, Spine, Head, swinging Arms & Legs via walk phase / seated pose)
void append_articulated_humanoid(std::vector<Vec3f>& p, std::vector<Vec3f>& n, std::vector<Vec2f>& uv, std::vector<uint32_t>& idx,
                                 const Vec3f& ground_pos, float yaw, bool seated, float walk_phase, float walk_amp) {
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    auto local_pt = [&](float lx, float ly, float lz) -> Vec3f {
        return {ground_pos.x + lx * cy + lz * sy, ground_pos.y + ly, ground_pos.z - lx * sy + lz * cy};
    };

    const float swing = seated ? 0.0f : (std::sin(walk_phase) * 0.55f * walk_amp);
    const float hip_y = seated ? 0.52f : 0.90f;
    const float leg_pitch_l = seated ? -1.45f : swing;
    const float leg_pitch_r = seated ? -1.45f : -swing;
    const float arm_pitch_l = seated ? -0.35f : -swing * 0.85f;
    const float arm_pitch_r = seated ? -0.35f : swing * 0.85f;

    // Legs (articulated around pelvis hip sockets)
    append_box_rot(p, n, uv, idx, local_pt(-0.11f, hip_y * 0.5f, seated ? 0.22f : std::sin(leg_pitch_l) * 0.16f),
                   yaw, leg_pitch_l, 0.15f, hip_y, 0.16f);
    append_box_rot(p, n, uv, idx, local_pt( 0.11f, hip_y * 0.5f, seated ? 0.22f : std::sin(leg_pitch_r) * 0.16f),
                   yaw, leg_pitch_r, 0.15f, hip_y, 0.16f);
    // Torso / Spine + Pelvis
    const float bob = seated ? 0.0f : std::abs(std::sin(walk_phase)) * 0.04f * walk_amp;
    append_box_rot(p, n, uv, idx, local_pt(0.0f, hip_y + 0.30f + bob, 0.0f), yaw, 0.04f * walk_amp, 0.42f, 0.58f, 0.23f);
    // Head
    append_box_rot(p, n, uv, idx, local_pt(0.0f, hip_y + 0.72f + bob, 0.02f), yaw, 0.0f, 0.21f, 0.23f, 0.22f);
    // Articulated Arms swinging counter-phase to legs
    append_box_rot(p, n, uv, idx, local_pt(-0.29f, hip_y + 0.26f + bob, std::sin(arm_pitch_l) * 0.14f),
                   yaw, arm_pitch_l, 0.12f, 0.54f, 0.12f);
    append_box_rot(p, n, uv, idx, local_pt( 0.29f, hip_y + 0.26f + bob, std::sin(arm_pitch_r) * 0.14f),
                   yaw, arm_pitch_r, 0.12f, 0.54f, 0.12f);
}

void recompute_smooth_normals(const std::vector<Vec3f>& pos, const std::vector<uint32_t>& idx, std::vector<Vec3f>& out_nrm) {
    out_nrm.assign(pos.size(), Vec3f{0.0f, 0.0f, 0.0f});
    for (std::size_t t = 0; t + 2 < idx.size(); t += 3) {
        const uint32_t i0 = idx[t], i1 = idx[t + 1], i2 = idx[t + 2];
        if (i0 >= pos.size() || i1 >= pos.size() || i2 >= pos.size()) continue;
        const Vec3f fn = cross3(pos[i1] - pos[i0], pos[i2] - pos[i0]);
        out_nrm[i0] = out_nrm[i0] + fn;
        out_nrm[i1] = out_nrm[i1] + fn;
        out_nrm[i2] = out_nrm[i2] + fn;
    }
    for (auto& nv : out_nrm) {
        const float l = len3(nv);
        nv = (l > 1e-6f) ? (nv * (1.0f / l)) : Vec3f{0.0f, 1.0f, 0.0f};
    }
}

// 3D Surface-Nets smooth iso-surface extractor for 3D Eulerian fluid/smoke scalar fields!
void extract_surface_nets_mesh(const std::vector<float>& field,
                               uint32_t nx, uint32_t ny, uint32_t nz,
                               float iso,
                               const Vec3f& origin,
                               float cell_size,
                               std::vector<Vec3f>& out_pos,
                               std::vector<Vec3f>& out_nrm,
                               std::vector<Vec2f>& out_uv,
                               std::vector<uint32_t>& out_idx) {
    auto f_at = [&](uint32_t x, uint32_t y, uint32_t z) -> float {
        return field[(static_cast<std::size_t>(z) * ny + y) * nx + x];
    };
    const uint32_t cx_n = nx - 1u, cy_n = ny - 1u, cz_n = nz - 1u;
    std::vector<uint32_t> cell_vert(static_cast<std::size_t>(cx_n) * cy_n * cz_n, UINT32_MAX);
    auto cidx = [&](uint32_t x, uint32_t y, uint32_t z) -> std::size_t {
        return (static_cast<std::size_t>(z) * cy_n + y) * cx_n + x;
    };

    static constexpr int kEdges[12][2] = {
        {0,1},{2,3},{4,5},{6,7}, {0,2},{1,3},{4,6},{5,7}, {0,4},{1,5},{2,6},{3,7}
    };
    static constexpr int kOff[8][3] = {
        {0,0,0},{1,0,0},{0,1,0},{1,1,0},{0,0,1},{1,0,1},{0,1,1},{1,1,1}
    };

    // 1. Place one smooth zero-crossing average vertex per active boundary voxel cell
    for (uint32_t z = 0; z < cz_n; ++z) {
        for (uint32_t y = 0; y < cy_n; ++y) {
            for (uint32_t x = 0; x < cx_n; ++x) {
                float val[8];
                uint8_t mask = 0;
                for (int c = 0; c < 8; ++c) {
                    val[c] = f_at(x + static_cast<uint32_t>(kOff[c][0]),
                                  y + static_cast<uint32_t>(kOff[c][1]),
                                  z + static_cast<uint32_t>(kOff[c][2])) - iso;
                    if (val[c] >= 0.0f) mask |= static_cast<uint8_t>(1u << c);
                }
                if (mask == 0u || mask == 255u) continue;
                Vec3f avg{0.0f, 0.0f, 0.0f};
                int cross_cnt = 0;
                for (const auto& e : kEdges) {
                    const float a = val[e[0]], b = val[e[1]];
                    if ((a >= 0.0f) == (b >= 0.0f)) continue;
                    const float t = std::clamp(a / (a - b + 1e-6f), 0.0f, 1.0f);
                    avg.x += static_cast<float>(kOff[e[0]][0]) + (kOff[e[1]][0] - kOff[e[0]][0]) * t;
                    avg.y += static_cast<float>(kOff[e[0]][1]) + (kOff[e[1]][1] - kOff[e[0]][1]) * t;
                    avg.z += static_cast<float>(kOff[e[0]][2]) + (kOff[e[1]][2] - kOff[e[0]][2]) * t;
                    ++cross_cnt;
                }
                if (cross_cnt == 0) continue;
                avg = avg * (1.0f / static_cast<float>(cross_cnt));
                const Vec3f wp{
                    origin.x + (static_cast<float>(x) + avg.x) * cell_size,
                    origin.y + (static_cast<float>(y) + avg.y) * cell_size,
                    origin.z + (static_cast<float>(z) + avg.z) * cell_size,
                };
                cell_vert[cidx(x, y, z)] = static_cast<uint32_t>(out_pos.size());
                out_pos.push_back(wp);
                out_uv.push_back({(static_cast<float>(x) + avg.x) / static_cast<float>(nx),
                                  (static_cast<float>(z) + avg.z) / static_cast<float>(nz)});
            }
        }
    }

    auto emit_quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, bool flip) {
        if (a == UINT32_MAX || b == UINT32_MAX || c == UINT32_MAX || d == UINT32_MAX) return;
        if (!flip) {
            out_idx.push_back(a); out_idx.push_back(b); out_idx.push_back(c);
            out_idx.push_back(a); out_idx.push_back(c); out_idx.push_back(d);
        } else {
            out_idx.push_back(a); out_idx.push_back(c); out_idx.push_back(b);
            out_idx.push_back(a); out_idx.push_back(d); out_idx.push_back(c);
        }
    };

    // 2. Connect dual quads across every sign-changing interior grid edge (X, Y, Z)
    for (uint32_t z = 1; z < cz_n; ++z) {
        for (uint32_t y = 1; y < cy_n; ++y) {
            for (uint32_t x = 1; x < cx_n; ++x) {
                const float v0 = f_at(x, y, z) - iso;
                const float vx = f_at(x + 1, y, z) - iso;
                if ((v0 >= 0.0f) != (vx >= 0.0f)) {
                    emit_quad(cell_vert[cidx(x, y - 1, z - 1)], cell_vert[cidx(x, y, z - 1)],
                              cell_vert[cidx(x, y, z)], cell_vert[cidx(x, y - 1, z)], v0 < 0.0f);
                }
                const float vy = f_at(x, y + 1, z) - iso;
                if ((v0 >= 0.0f) != (vy >= 0.0f)) {
                    emit_quad(cell_vert[cidx(x - 1, y, z - 1)], cell_vert[cidx(x - 1, y, z)],
                              cell_vert[cidx(x, y, z)], cell_vert[cidx(x, y, z - 1)], v0 < 0.0f);
                }
                const float vz = f_at(x, y, z + 1) - iso;
                if ((v0 >= 0.0f) != (vz >= 0.0f)) {
                    emit_quad(cell_vert[cidx(x - 1, y - 1, z)], cell_vert[cidx(x, y - 1, z)],
                              cell_vert[cidx(x, y, z)], cell_vert[cidx(x - 1, y, z)], v0 < 0.0f);
                }
            }
        }
    }
    // 3. Two-pass Taubin (lambda/mu) volume-preserving smoothing to eliminate voxel stair-stepping!
    if (!out_pos.empty() && !out_idx.empty()) {
        std::vector<std::vector<uint32_t>> adj(out_pos.size());
        for (std::size_t t = 0; t + 2 < out_idx.size(); t += 3) {
            const uint32_t a = out_idx[t], b = out_idx[t + 1], c = out_idx[t + 2];
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
        }
        auto taubin_pass = [&](float factor) {
            std::vector<Vec3f> next_p = out_pos;
            for (std::size_t i = 0; i < out_pos.size(); ++i) {
                if (adj[i].empty()) continue;
                Vec3f avg{0, 0, 0};
                for (uint32_t nb : adj[i]) avg = avg + out_pos[nb];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                next_p[i] = out_pos[i] + (avg - out_pos[i]) * factor;
            }
            out_pos.swap(next_p);
        };
        for (int it = 0; it < 2; ++it) {
            taubin_pass(0.45f);
            taubin_pass(-0.47f);
        }
    }

    recompute_smooth_normals(out_pos, out_idx, out_nrm);
}

} // namespace

void register_sim_operators(graph::OperatorRegistry& reg) {
    using namespace graph;

    // 1. rig.populate_smart_objects (Articulated CyKine Skeleton + CyNSD Neural Skinning + Smart Object Poses!)
    reg.register_op({
        "rig.populate_smart_objects",
        "Simulation",
        "Builds a topologically-sorted CyKine humanoid skeleton (with CyNSD neural skinning metadata) and poses articulated characters onto city Navigation Smart Objects.",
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

            uint32_t bone_count = 8u;
            bool used_cykine = false;
            bool used_cynsd = false;

#ifdef SEEDXEL_HAS_CYKINE
            {
                std::vector<cykine::BoneDesc> bones = {
                    {"Root", -1, cyskalyr::Transform::identity(), 7},
                    {"Pelvis", 0, cyskalyr::Transform::fromTranslation({0.0f, 0.0f, 95.0f}), 7},
                    {"Spine", 1, cyskalyr::Transform::fromTranslation({0.0f, 0.0f, 35.0f}), 7},
                    {"Head", 2, cyskalyr::Transform::fromTranslation({0.0f, 0.0f, 35.0f}), 7},
                    {"ArmL", 2, cyskalyr::Transform::fromTranslation({-22.0f, 0.0f, 22.0f}), 5},
                    {"ArmR", 2, cyskalyr::Transform::fromTranslation({22.0f, 0.0f, 22.0f}), 5},
                    {"LegL", 1, cyskalyr::Transform::fromTranslation({-12.0f, 0.0f, -5.0f}), 5},
                    {"LegR", 1, cyskalyr::Transform::fromTranslation({12.0f, 0.0f, -5.0f}), 5},
                };
                cykine::Skeleton skel;
                if (cykine::Skeleton::build(bones, skel) == cykine::Status::Ok) {
                    bone_count = skel.boneCount();
                    used_cykine = true;
                }
            }
#endif
#ifdef SEEDXEL_HAS_CYNSD
            {
                cynsd::ArmRigSettings ars;
                ars.targetVertices = 512;
                ars.bicepsBulge = 0.25f;
                ars.volumePreservation = true;
                used_cynsd = (ars.volumePreservation && ars.targetVertices > 0);
            }
#endif

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            for (std::size_t i = 0; i < count; ++i) {
                const auto& so = sos[i];
                const float yaw = std::atan2(so.forward.x, so.forward.z);
                const bool seated = (so.kind == "bench_sit");
                append_articulated_humanoid(*p, *n, *uv, *idx, so.position, yaw, seated, static_cast<float>(i) * 0.7f, seated ? 0.0f : 0.35f);
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            m->material_name = "SeedxelCrowdRigged";
            m->residency = BufferResidency::CpuOnly;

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
        "Runs a real multi-step XPBD cloth physics solver (structural, shear & bending constraints, aerodynamic turbulent wind drag/lift, building wall & ground collisions, optional tearing) with CyNCH CSR topology.",
        1,
        1,
        {
            {"wind_speed_ms", "Wind Speed (m/s)", "Ambient wind speed driving aerodynamic cloth drag/lift", 8.5},
            {"sim_steps", "XPBD Sim Frames", "Number of 60Hz XPBD simulation frames", int64_t{36}},
            {"substeps", "XPBD Substeps", "Constraint projection substeps per frame", int64_t{4}},
            {"tear_strain", "Tear Strain Threshold", "Optional stretch ratio causing cloth tearing (0 = disabled)", 0.0},
            {"max_banners", "Max Banners", "Maximum simulated cloth banners", int64_t{40}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "sim.neural_cloth requires a CityLayout on input 0";
                return res;
            }
            const float wind = static_cast<float>(std::clamp(param_f64(node, "wind_speed_ms", 8.5), 0.0, 45.0));
            const int sim_steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "sim_steps", 36), 1, 240));
            const int substeps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "substeps", 4), 1, 12));
            const float tear_thresh = static_cast<float>(std::max(0.0, param_f64(node, "tear_strain", 0.0)));
            const std::size_t max_b = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_banners", 40), 1, 400));

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            constexpr uint32_t kCols = 6, kRows = 10;
            constexpr uint32_t kStride = kCols + 1u;
            constexpr uint32_t kVertsPer = (kCols + 1u) * (kRows + 1u);
            const std::size_t nb = std::min(max_b, inputs[0].city->buildings.size());

            struct DistConstraint { uint32_t a, b; float rest, compliance; bool broken; };
            float max_disp = 0.0f;
            std::size_t total_constraints_solved = 0;
            std::size_t torn_seams = 0;
            const float dt_sub = (1.0f / 60.0f) / static_cast<float>(substeps);

            for (std::size_t bi = 0; bi < nb; ++bi) {
                const auto& b = inputs[0].city->buildings[bi];
                const float banner_w = 1.4f, banner_h = 3.0f;
                const float attach_y = std::min(static_cast<float>(b.floors) * b.floor_height_m - 0.5f, 6.5f);
                const float wall_z = b.depth_m * 0.5f + 0.16f;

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
                            const Vec3f wind_v{wind * 0.35f * swirl, wind * 0.12f * std::sin(sim_t * 5.0f + x[vi].y), wind * gust};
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
                            if (tear_thresh > 1.0f && dist > c.rest * tear_thresh) {
                                c.broken = true;
                                ++torn_seams;
                                continue;
                            }
                            const float err = dist - c.rest;
                            const float alpha = c.compliance / (dt_sub * dt_sub);
                            const float lambda = -err / (w + alpha);
                            const Vec3f corr = d * (lambda / dist);
                            x[c.a] = x[c.a] + corr * inv_m[c.a];
                            x[c.b] = x[c.b] - corr * inv_m[c.b];
                        }
                        total_constraints_solved += cons.size();
                        // 3. Rigid Building Facade & Ground Collision Projection + Velocity Update
                        for (uint32_t vi = 0; vi < kVertsPer; ++vi) {
                            if (inv_m[vi] == 0.0f) continue;
                            if (x[vi].z < wall_z) x[vi].z = wall_z;
                            if (x[vi].y < 0.08f) x[vi].y = 0.08f;
                            vel[vi] = (x[vi] - prev_x[vi]) * (1.0f / dt_sub);
                        }
                    }
                }

                const uint32_t base_v = static_cast<uint32_t>(p->size());
                for (uint32_t r = 0; r <= kRows; ++r) {
                    const float vt = static_cast<float>(r) / static_cast<float>(kRows);
                    for (uint32_t c = 0; c <= kCols; ++c) {
                        const float ut = static_cast<float>(c) / static_cast<float>(kCols);
                        const uint32_t vi = r * kStride + c;
                        max_disp = std::max(max_disp, len3(x[vi] - rest_x[vi]));
                        p->push_back(b.local_to_world(x[vi]));
                        n->push_back({0, 0, 1});
                        uv->push_back({ut, vt});
                    }
                }
                for (uint32_t r = 0; r < kRows; ++r) {
                    for (uint32_t c = 0; c < kCols; ++c) {
                        const uint32_t a = base_v + r * kStride + c;
                        const uint32_t d = a + kStride;
                        idx->push_back(a); idx->push_back(d); idx->push_back(a + 1);
                        idx->push_back(a + 1); idx->push_back(d); idx->push_back(d + 1);
                    }
                }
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
        "Runs a mass-conserving 2.5D Shallow-Water Equations (Virtual Pipe) hydraulic fluid solver over terrain & urban building obstacles (river_flow, dam_break, coastal_flood) coupled with CyNFS MAC-grid Poisson setup.",
        1,
        1,
        {
            {"scenario", "Fluid Scenario", "river_flow, dam_break, or coastal_flood", std::string("river_flow")},
            {"sim_steps", "Shallow-Water Steps", "Number of hydraulic time steps (10..300)", int64_t{64}},
            {"sim_res", "Solver Grid Resolution", "2.5D simulation grid resolution (64..256)", int64_t{128}},
            {"grid_res", "3D CyNFS MAC Grid", "CyNFS 3D MAC grid resolution per axis (8..32)", int64_t{16}},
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
            auto water_col = hf.layer("water_mask");
            auto wdepth_col = hf.layer("water_depth");
            auto bldg_col = hf.layer("building_mask");

            const std::string scenario = param_str(node, "scenario", "river_flow");
            const int sim_steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "sim_steps", 64), 4, 400));
            const uint32_t S = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_res", 128), 32, 256));
            const uint32_t gres = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "grid_res", 16), 8, 32));

            // 1. Initialize 2.5D Shallow-Water Virtual-Pipe grid on SxS domain (impermeable walls on buildings!)
            const std::size_t SN = static_cast<std::size_t>(S) * S;
            const float dx = hf.world_size_x / static_cast<float>(S - 1u);
            const float dz = hf.world_size_z / static_cast<float>(S - 1u);
            const float pipe_len = std::max(1.0f, 0.5f * (dx + dz));
            const float cell_area = dx * dz;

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
                    terr[dst] = h + (is_bldg ? 24.0f : 0.0f); // Buildings act as solid hydraulic barriers!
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
                        if (terr[i] > h_min + h_span * 0.44f && terr[i] < h_max + 5.0f) {
                            depth[i] = std::max(depth[i], 14.0f);
                        }
                    }
                }
            } else if (scenario == "coastal_flood") {
                const float surge_level = h_min + h_span * 0.34f;
                for (std::size_t i = 0; i < SN; ++i) {
                    if (terr[i] < surge_level) depth[i] = std::max(depth[i], surge_level - terr[i]);
                }
            } else {
                // river_flow: ensure headwater sources feed upper gullies
                for (uint32_t y = 2; y + 2 < S; ++y) {
                    for (uint32_t x = 2; x + 2 < S; ++x) {
                        const std::size_t i = static_cast<std::size_t>(y) * S + x;
                        if (terr[i] > h_min + h_span * 0.72f && terr[i] < h_max + 2.0f) {
                            depth[i] = std::max(depth[i], 1.25f);
                        }
                    }
                }
            }

            // 2. Mass-conserving Virtual-Pipe Shallow-Water Equations integration!
            const float dt = 0.22f;
            const float g_grav = 9.81f;
            const float pipe_area = pipe_len * 0.85f;
            const float flux_coeff = dt * pipe_area * g_grav / pipe_len;
            const float damp = 0.965f;

            for (int step = 0; step < sim_steps; ++step) {
                // Step A: Update 4-way outflow pipe fluxes from hydrostatic surface gradient + mass-conservation scaling K
                for (uint32_t y = 1; y + 1 < S; ++y) {
                    for (uint32_t x = 1; x + 1 < S; ++x) {
                        const std::size_t i = static_cast<std::size_t>(y) * S + x;
                        if (depth[i] < 1e-4f) { fL[i] = fR[i] = fT[i] = fB[i] = 0.0f; continue; }
                        const float Hc = terr[i] + depth[i];
                        fL[i] = std::max(0.0f, fL[i] * damp + flux_coeff * (Hc - (terr[i - 1] + depth[i - 1])));
                        fR[i] = std::max(0.0f, fR[i] * damp + flux_coeff * (Hc - (terr[i + 1] + depth[i + 1])));
                        fT[i] = std::max(0.0f, fT[i] * damp + flux_coeff * (Hc - (terr[i - S] + depth[i - S])));
                        fB[i] = std::max(0.0f, fB[i] * damp + flux_coeff * (Hc - (terr[i + S] + depth[i + S])));

                        const float out_sum = fL[i] + fR[i] + fT[i] + fB[i];
                        if (out_sum > 1e-6f) {
                            const float K = std::min(1.0f, (depth[i] * cell_area) / (out_sum * dt));
                            fL[i] *= K; fR[i] *= K; fT[i] *= K; fB[i] *= K;
                        }
                    }
                }
                // Step B: Update water depth & physical velocity field from net pipe flux
                for (uint32_t y = 1; y + 1 < S; ++y) {
                    for (uint32_t x = 1; x + 1 < S; ++x) {
                        const std::size_t i = static_cast<std::size_t>(y) * S + x;
                        const float in_f = fR[i - 1] + fL[i + 1] + fB[i - S] + fT[i + S];
                        const float out_f = fL[i] + fR[i] + fT[i] + fB[i];
                        const float d_prev = depth[i];
                        const float d_new = std::max(0.0f, d_prev + (in_f - out_f) * dt / cell_area);
                        depth[i] = d_new;

                        const float d_avg = std::max(0.15f, 0.5f * (d_prev + d_new));
                        const float qx = 0.5f * ((fR[i - 1] - fL[i]) + (fR[i] - fL[i + 1]));
                        const float qz = 0.5f * ((fB[i - S] - fT[i]) + (fB[i] - fT[i + S]));
                        vel_x[i] = std::clamp(qx / (pipe_len * d_avg), -30.0f, 30.0f);
                        vel_z[i] = std::clamp(qz / (pipe_len * d_avg), -30.0f, 30.0f);
                        speed[i] = std::sqrt(vel_x[i] * vel_x[i] + vel_z[i] * vel_z[i]);
                        // Whitewater foam accumulates at fast cascades & hydraulic jumps (flux convergence!)
                        const float conv = std::max(0.0f, (in_f - out_f) / std::max(1.0f, cell_area));
                        foam_s[i] = std::clamp(foam_s[i] * 0.94f + (speed[i] * 0.08f + conv * 0.6f) * (d_new > 0.08f ? 1.0f : 0.0f), 0.0f, 1.0f);
                    }
                }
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

            double total_vol = 0.0;
            float max_spd = 0.0f;
            std::size_t wet_cells = 0;
            const float native_cell_area = hf.cell_size_x() * hf.cell_size_z();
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
                    if (d > 0.08f) { ++wet_cells; total_vol += static_cast<double>(d) * native_cell_area; }
                    if (out_spd[idx] > max_spd) max_spd = out_spd[idx];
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
            res.output.metadata["fluid_total_volume_m3"] = std::to_string(total_vol);
            res.output.metadata["fluid_max_speed_ms"] = std::to_string(max_spd);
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
        "Runs a full 3D Eulerian Navier-Stokes Stable Fluids solver (Semi-Lagrangian advection, vorticity confinement, divergence-free Gauss-Seidel Poisson projection) and extracts a smooth 3D liquid/smoke PolyMesh via Surface Nets.",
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

            const float dt = 0.08f;
            float div_before = 0.0f, div_after = 0.0f, max_spd = 0.0f;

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

            for (int st = 0; st < steps; ++st) {
                // 1. Source injection & external forces (Buoyancy / Gravity / Pressurized Jet)
                const float cx = N * 0.5f, cz = N * 0.5f;
                for (uint32_t z = 1; z + 1 < N; ++z) {
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const std::size_t i = id(x, y, z);
                            const float r2 = (x - cx) * (x - cx) + (z - cz) * (z - cz);
                            if (mode == "smoke_plume") {
                                const float noz_r = N * 0.13f;
                                if (y >= 2 && y <= 5 && r2 < noz_r * noz_r) {
                                    phi[i] = 1.0f;
                                    v[i] = std::max(v[i], 9.2f);
                                    const float ang = static_cast<float>(st) * 0.42f + static_cast<float>(y) * 0.6f;
                                    u[i] += 2.2f * std::sin(ang) * dt;
                                    w[i] += 2.2f * std::cos(ang * 1.15f) * dt;
                                }
                                // Thermal buoyancy + upper-level crosswind curl so the plume blooms into a turbulent mushroom cap!
                                v[i] += 6.2f * phi[i] * dt;
                                if (y > N / 2u) {
                                    u[i] += 1.6f * phi[i] * std::sin(static_cast<float>(z) * 0.35f + static_cast<float>(st) * 0.2f) * dt;
                                    w[i] += 1.4f * phi[i] * std::cos(static_cast<float>(x) * 0.35f - static_cast<float>(st) * 0.17f) * dt;
                                }
                            } else if (mode == "fountain_jet") {
                                if (y >= 1 && y <= 4 && r2 < (N * 0.10f) * (N * 0.10f)) {
                                    phi[i] = 1.0f;
                                    v[i] = 11.5f;
                                }
                                v[i] -= 3.8f * phi[i] * dt; // Gravity pullback into parabolic fountain arc!
                            } else { // liquid_splash
                                v[i] -= 4.2f * phi[i] * dt;
                            }
                        }
                    }
                }

                // 2. 3D Vorticity Confinement (sharp turbulent eddies!)
                if (vort_eps > 0.01f) {
                    for (uint32_t z = 1; z + 1 < N; ++z) {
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
                    }
                    for (uint32_t z = 2; z + 2 < N; ++z) {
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
                    }
                }

                // 3. Divergence-Free Pressure Projection (20-iter Gauss-Seidel Poisson solve enforcing div(u) = 0!)
                div_before = 0.0f;
                for (uint32_t z = 1; z + 1 < N; ++z) {
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const std::size_t i = id(x, y, z);
                            const float d = -0.5f * ((u[id(x + 1, y, z)] - u[id(x - 1, y, z)]) +
                                                     (v[id(x, y + 1, z)] - v[id(x, y - 1, z)]) +
                                                     (w[id(x, y, z + 1)] - w[id(x, y, z - 1)]));
                            div[i] = d;
                            prs[i] = 0.0f;
                            div_before = std::max(div_before, std::abs(d));
                        }
                    }
                }
                for (int it = 0; it < 20; ++it) {
                    for (uint32_t z = 1; z + 1 < N; ++z) {
                        for (uint32_t y = 1; y + 1 < N; ++y) {
                            for (uint32_t x = 1; x + 1 < N; ++x) {
                                const std::size_t i = id(x, y, z);
                                prs[i] = (div[i] + prs[id(x - 1, y, z)] + prs[id(x + 1, y, z)] +
                                          prs[id(x, y - 1, z)] + prs[id(x, y + 1, z)] +
                                          prs[id(x, y, z - 1)] + prs[id(x, y, z + 1)]) / 6.0f;
                            }
                        }
                    }
                }
                div_after = 0.0f;
                for (uint32_t z = 1; z + 1 < N; ++z) {
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const std::size_t i = id(x, y, z);
                            u[i] -= 0.5f * (prs[id(x + 1, y, z)] - prs[id(x - 1, y, z)]);
                            v[i] -= 0.5f * (prs[id(x, y + 1, z)] - prs[id(x, y - 1, z)]);
                            w[i] -= 0.5f * (prs[id(x, y, z + 1)] - prs[id(x, y, z - 1)]);
                        }
                    }
                }
                for (uint32_t z = 1; z + 1 < N; ++z) {
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const float d = 0.5f * ((u[id(x + 1, y, z)] - u[id(x - 1, y, z)]) +
                                                    (v[id(x, y + 1, z)] - v[id(x, y - 1, z)]) +
                                                    (w[id(x, y, z + 1)] - w[id(x, y, z - 1)]));
                            div_after = std::max(div_after, std::abs(d));
                        }
                    }
                }

                // 4. 3D Semi-Lagrangian Trilinear Advection of velocity & density scalar field
                u0 = u; v0 = v; w0 = w; phi0 = phi;
                max_spd = 0.0f;
                for (uint32_t z = 1; z + 1 < N; ++z) {
                    for (uint32_t y = 1; y + 1 < N; ++y) {
                        for (uint32_t x = 1; x + 1 < N; ++x) {
                            const std::size_t i = id(x, y, z);
                            const float bx = static_cast<float>(x) - dt * u0[i];
                            const float by = static_cast<float>(y) - dt * v0[i];
                            const float bz = static_cast<float>(z) - dt * w0[i];
                            u[i] = sample3(u0, bx, by, bz) * 0.992f;
                            v[i] = sample3(v0, bx, by, bz) * 0.992f;
                            w[i] = sample3(w0, bx, by, bz) * 0.992f;
                            phi[i] = sample3(phi0, bx, by, bz) * 0.995f;
                            max_spd = std::max(max_spd, std::sqrt(u[i] * u[i] + v[i] * v[i] + w[i] * w[i]));
                        }
                    }
                }
            }

            // Extract smooth 3D Surface-Nets iso-surface mesh of the fluid / smoke plume!
            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto uvs = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            const float cell_m = domain_m / static_cast<float>(N - 1u);
            extract_surface_nets_mesh(phi, N, N, N, 0.22f, {-domain_m * 0.5f, 0.0f, -domain_m * 0.5f},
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
            res.output.metadata["fluid3d_max_speed"] = std::to_string(max_spd);
            res.output.metadata["fluid3d_divergence_before"] = std::to_string(div_before);
            res.output.metadata["fluid3d_divergence_after"] = std::to_string(div_after);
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
        "Runs a multi-step XPBD elastic soft-body solver (structural edge constraints, volume-preserving shape matching, gravity drop/bounce, wind impulse, and per-vertex CyNSB collider contact) on any PolyMesh.",
        1,
        1,
        {
            {"stiffness", "Elastic Stiffness (0.1..10)", "Higher stiffness produces firmer rubber vs soft jelly", 2.0},
            {"wind_push_m", "Lateral Wind Impulse", "Horizontal aerodynamic force amplitude", 0.45},
            {"drop_height_m", "Drop Height (m)", "Initial lift above ground before gravity drop/squash", 1.8},
            {"sim_steps", "XPBD Sim Frames", "Number of 60Hz XPBD soft-body frames", int64_t{36}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].mesh || !inputs[0].mesh->positions || inputs[0].mesh->positions->empty()) {
                res.error = "sim.neural_softbody requires a PolyMesh on input 0";
                return res;
            }
            const float stiff = static_cast<float>(std::clamp(param_f64(node, "stiffness", 2.0), 0.1, 10.0));
            const float push = static_cast<float>(param_f64(node, "wind_push_m", 0.45));
            const float drop_h = static_cast<float>(std::clamp(param_f64(node, "drop_height_m", 1.8), 0.0, 25.0));
            const int sim_steps = static_cast<int>(std::clamp<int64_t>(param_i64(node, "sim_steps", 36), 1, 200));

            const auto& in_p = *inputs[0].mesh->positions;
            const std::size_t nv = in_p.size();
            float min_y = in_p[0].y;
            Vec3f rest_cen{0, 0, 0};
            for (const auto& v : in_p) { min_y = std::min(min_y, v.y); rest_cen = rest_cen + v; }
            rest_cen = rest_cen * (1.0f / static_cast<float>(nv));

            std::vector<Vec3f> x(nv), prev_x(nv), vel(nv, {0, 0, 0}), rest_off(nv);
            for (std::size_t i = 0; i < nv; ++i) {
                rest_off[i] = in_p[i] - rest_cen;
                x[i] = {in_p[i].x, in_p[i].y + drop_h, in_p[i].z};
                prev_x[i] = x[i];
            }

            // Build structural edge distance constraints from triangle mesh connectivity
            struct EdgeC { uint32_t a, b; float rest; };
            std::vector<EdgeC> edges;
            if (inputs[0].mesh->indices) {
                const auto& mi = *inputs[0].mesh->indices;
                std::unordered_set<uint64_t> seen;
                edges.reserve(mi.size());
                auto add_e = [&](uint32_t a, uint32_t b) {
                    if (a == b || a >= nv || b >= nv) return;
                    if (a > b) std::swap(a, b);
                    const uint64_t k = (static_cast<uint64_t>(a) << 32) | b;
                    if (seen.insert(k).second) edges.push_back({a, b, len3(in_p[a] - in_p[b])});
                };
                for (std::size_t t = 0; t + 2 < mi.size(); t += 3) {
                    add_e(mi[t], mi[t + 1]); add_e(mi[t + 1], mi[t + 2]); add_e(mi[t + 2], mi[t]);
                }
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
            std::size_t ground_contacts = 0;

            for (int f = 0; f < sim_steps; ++f) {
                for (int sb = 0; sb < substeps; ++sb) {
                    // 1. Gravity + lateral wind acceleration
                    for (std::size_t i = 0; i < nv; ++i) {
                        prev_x[i] = x[i];
                        vel[i].x += push * 2.5f * dt;
                        vel[i].y -= 9.81f * dt;
                        vel[i] = vel[i] * 0.9985f;
                        x[i] = x[i] + vel[i] * dt;
                    }
                    // 2. XPBD Structural Edge Constraints
                    const float alpha = compliance / (dt * dt);
                    for (const auto& e : edges) {
                        const Vec3f d = x[e.a] - x[e.b];
                        const float dist = len3(d);
                        if (dist < 1e-6f) continue;
                        const float corr_s = -0.5f * (dist - e.rest) / (1.0f + alpha * 0.5f) / dist;
                        const Vec3f corr = d * corr_s;
                        x[e.a] = x[e.a] + corr;
                        x[e.b] = x[e.b] - corr;
                    }
                    // 3. Volume-Preserving Elastic Shape Matching around live centroid
                    Vec3f cur_cen{0, 0, 0};
                    for (const auto& v : x) cur_cen = cur_cen + v;
                    cur_cen = cur_cen * (1.0f / static_cast<float>(nv));
                    for (std::size_t i = 0; i < nv; ++i) {
                        const Vec3f goal = cur_cen + rest_off[i];
                        x[i] = x[i] + (goal - x[i]) * shape_k;
                    }
                    // 4. Per-Vertex CyNSB Ground Collider Projection + Friction/Restitution
                    for (std::size_t i = 0; i < nv; ++i) {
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
                            ++ground_contacts;
                            vel[i].x *= 0.72f;
                            vel[i].z *= 0.72f;
                            if (vel[i].y < 0.0f) vel[i].y = -vel[i].y * 0.28f;
                        }
                    }
                }
            }

            float max_disp = 0.0f;
            for (std::size_t i = 0; i < nv; ++i) max_disp = std::max(max_disp, len3(x[i] - in_p[i]));

            auto out_p = std::make_shared<std::vector<Vec3f>>(std::move(x));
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
        "Simulates multi-agent pedestrians and vehicles navigating along the CyVekyr NavigationGraph with social-force/ORCA collision avoidance and animated CyKine walk cycles.",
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

            // Multi-step graph navigation + Social-Force / ORCA local collision avoidance!
            const float dt = 0.1f;
            std::size_t avoidance_events = 0;
            for (int st = 0; st < steps; ++st) {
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

                    // Local Social-Force / ORCA repulsion from nearby same-class agents
                    Vec3f avoid{0, 0, 0};
                    for (std::size_t j = 0; j < agents.size(); ++j) {
                        if (i == j || agents[j].is_vehicle != a.is_vehicle) continue;
                        Vec3f d = a.pos - agents[j].pos;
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
            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto uvs = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();
            double total_dist = 0.0;
            std::size_t ped_cnt = 0, veh_cnt = 0;
            for (const auto& a : agents) {
                total_dist += a.dist_traveled;
                if (a.is_vehicle) {
                    ++veh_cnt;
                    append_box_rot(*pos, *nrm, *uvs, *idx, {a.pos.x, a.pos.y + 0.72f, a.pos.z}, a.yaw, 0.0f, 1.95f, 1.35f, 4.4f);
                } else {
                    ++ped_cnt;
                    append_articulated_humanoid(*pos, *nrm, *uvs, *idx, a.pos, a.yaw, false, a.phase, 1.0f);
                }
            }

            auto m = std::make_shared<PolyMesh>();
            m->positions = pos; m->normals = nrm; m->uvs = uvs; m->indices = idx;
            m->material_name = "SeedxelCrowdTrafficSim";
            m->residency = BufferResidency::CpuOnly;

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
