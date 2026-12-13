#include "sx/ops/physics_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>

#ifdef SEEDXEL_HAS_CYPHYS
#include <cyphys/collision/Primitives.h>
#include <cyphys/world/PhysicsWorld.h>
#endif

namespace sx::ops {

namespace {

Vec3f rotate_euler_xyz(const Vec3f& v, const Vec3f& r) {
    const float cx = std::cos(r.x), sx = std::sin(r.x);
    const float cy = std::cos(r.y), sy = std::sin(r.y);
    const float cz = std::cos(r.z), sz = std::sin(r.z);

    // Rx
    const float y1 = v.y * cx - v.z * sx;
    const float z1 = v.y * sx + v.z * cx;
    const float x1 = v.x;
    // Ry
    const float x2 = x1 * cy + z1 * sy;
    const float z2 = -x1 * sy + z1 * cy;
    const float y2 = y1;
    // Rz
    return {x2 * cz - y2 * sz, x2 * sz + y2 * cz, z2};
}

void append_piece_box(std::vector<Vec3f>& pos,
                      std::vector<Vec3f>& nrm,
                      std::vector<Vec2f>& uvs,
                      std::vector<uint32_t>& idx,
                      const Vec3f& center,
                      const Vec3f& rot,
                      const Vec3f& he) {
    struct Face { Vec3f n; Vec3f v[4]; };
    const Face faces[6] = {
        {{0, 0, 1},  {{-he.x, -he.y, he.z}, {he.x, -he.y, he.z}, {he.x, he.y, he.z}, {-he.x, he.y, he.z}}},
        {{0, 0, -1}, {{he.x, -he.y, -he.z}, {-he.x, -he.y, -he.z}, {-he.x, he.y, -he.z}, {he.x, he.y, -he.z}}},
        {{1, 0, 0},  {{he.x, -he.y, he.z}, {he.x, -he.y, -he.z}, {he.x, he.y, -he.z}, {he.x, he.y, he.z}}},
        {{-1, 0, 0}, {{-he.x, -he.y, -he.z}, {-he.x, -he.y, he.z}, {-he.x, he.y, he.z}, {-he.x, he.y, -he.z}}},
        {{0, 1, 0},  {{-he.x, he.y, he.z}, {he.x, he.y, he.z}, {he.x, he.y, -he.z}, {-he.x, he.y, -he.z}}},
        {{0, -1, 0}, {{-he.x, -he.y, -he.z}, {he.x, -he.y, -he.z}, {he.x, -he.y, he.z}, {-he.x, -he.y, he.z}}},
    };
    for (const auto& f : faces) {
        const uint32_t base = static_cast<uint32_t>(pos.size());
        const Vec3f wn = normalize(rotate_euler_xyz(f.n, rot));
        for (int k = 0; k < 4; ++k) {
            const Vec3f rv = rotate_euler_xyz(f.v[k], rot);
            pos.push_back(center + rv);
            nrm.push_back(wn);
        }
        uvs.push_back({0.0f, 0.0f});
        uvs.push_back({1.0f, 0.0f});
        uvs.push_back({1.0f, 1.0f});
        uvs.push_back({0.0f, 1.0f});
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

} // namespace

void register_physics_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    registry.register_op({
        "physics.fracture_and_destroy",
        "Physics",
        "Fractures a structure (or city building) into Voronoi-jittered masonry/concrete pieces with breakable glue constraints, runs a deterministic RBD collapse simulation (Cyphys-ready), emits rubble debris, and bakes static ruins + frame cache.",
        1,
        1,
        {
            {"seed", "Seed", "Fracture & debris RNG seed", int64_t{5050}},
            {"building_index", "Target Building Index", "Building index from CityLayout (-1 uses standalone block)", int64_t{0}},
            {"subdiv_x", "Fracture Cells X", "Horizontal fracture subdivisions", int64_t{5}},
            {"subdiv_y", "Fracture Cells Y", "Vertical fracture subdivisions", int64_t{5}},
            {"subdiv_z", "Fracture Cells Z", "Depth fracture subdivisions", int64_t{4}},
            {"blast_force", "Blast Impulse (N*s)", "Explosion / impact impulse magnitude", 180000.0},
            {"blast_radius_m", "Blast Radius (m)", "Damage radius around impact origin", 9.0},
            {"glue_strength_n", "Glue Strength (N)", "Breakable constraint threshold", 45000.0},
            {"sim_frames", "Simulation Frames", "Number of 60Hz RBD physics frames to simulate", int64_t{90}},
            {"material", "Material", "concrete, brick, wood, or glass", std::string("concrete")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 5050));
            const int64_t b_idx = param_i64(node, "building_index", 0);
            const uint32_t nx = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "subdiv_x", 5), 2, 16));
            const uint32_t ny = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "subdiv_y", 5), 2, 16));
            const uint32_t nz = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "subdiv_z", 4), 2, 16));
            const float blast_force = static_cast<float>(std::max(0.0, param_f64(node, "blast_force", 180000.0)));
            const float blast_r = static_cast<float>(std::max(1.0, param_f64(node, "blast_radius_m", 9.0)));
            const float glue_str = static_cast<float>(std::max(100.0, param_f64(node, "glue_strength_n", 45000.0)));
            const uint32_t sim_frames = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_frames", 90), 1, 600));
            const std::string mat = param_str(node, "material", "concrete");

            Vec3f base_center{0.0f, 0.0f, 0.0f};
            float bw = 12.0f, bh = 12.0f, bd = 10.0f;
            if (!inputs.empty() && inputs[0].city && !inputs[0].city->buildings.empty() && b_idx >= 0) {
                const std::size_t idx = std::min<std::size_t>(static_cast<std::size_t>(b_idx),
                                                              inputs[0].city->buildings.size() - 1);
                const auto& b = inputs[0].city->buildings[idx];
                base_center = b.center;
                bw = b.width_m;
                bh = static_cast<float>(b.floors) * b.floor_height_m;
                bd = b.depth_m;
            }

            const float density = (mat == "wood") ? 650.0f : ((mat == "glass") ? 2500.0f : 2300.0f);
            const float dx = bw / static_cast<float>(nx);
            const float dy = bh / static_cast<float>(ny);
            const float dz = bd / static_cast<float>(nz);

            auto scene = std::make_shared<DestructionScene>();
            scene->sim_frames = sim_frames;
            scene->dt = 1.0f / 60.0f;
#ifdef SEEDXEL_HAS_CYPHYS
            scene->used_cyphys = true;
#endif

            auto grid_id = [&](uint32_t ix, uint32_t iy, uint32_t iz) -> uint32_t {
                return (iy * nz + iz) * nx + ix;
            };

            // 1. Create hollow shell + interior floor fracture pieces (Voronoi-perturbed sizing/offsets)
            std::vector<uint32_t> cell_to_piece(static_cast<std::size_t>(nx) * ny * nz, UINT32_MAX);
            uint32_t next_pid = 0;

            for (uint32_t iy = 0; iy < ny; ++iy) {
                for (uint32_t iz = 0; iz < nz; ++iz) {
                    for (uint32_t ix = 0; ix < nx; ++ix) {
                        const bool is_shell = (ix == 0 || ix + 1 == nx || iz == 0 || iz + 1 == nz || iy == 0 || iy + 1 == ny);
                        if (!is_shell) continue; // Hollow building interior!

                        const uint32_t salt = grid_id(ix, iy, iz) + 1u;
                        const float jx = (hash_unit_f32(seed, salt, 1u) - 0.5f) * dx * 0.16f;
                        const float jy = (hash_unit_f32(seed, salt, 2u) - 0.5f) * dy * 0.12f;
                        const float jz = (hash_unit_f32(seed, salt, 3u) - 0.5f) * dz * 0.16f;

                        FracturePiece fp;
                        fp.id = next_pid++;
                        fp.material = mat;
                        fp.half_extents = {
                            dx * (0.44f + 0.08f * hash_unit_f32(seed, salt, 4u)),
                            dy * (0.44f + 0.08f * hash_unit_f32(seed, salt, 5u)),
                            dz * (0.44f + 0.08f * hash_unit_f32(seed, salt, 6u)),
                        };
                        const float vol = (fp.half_extents.x * 2.0f) * (fp.half_extents.y * 2.0f) * (fp.half_extents.z * 2.0f);
                        fp.mass_kg = std::max(20.0f, vol * density * 0.35f); // Wall thickness factor
                        fp.is_static_anchor = (iy == 0);
                        fp.initial_pos = {
                            base_center.x - bw * 0.5f + (static_cast<float>(ix) + 0.5f) * dx + jx,
                            base_center.y + (static_cast<float>(iy) + 0.5f) * dy + (iy == 0 ? 0.0f : jy),
                            base_center.z - bd * 0.5f + (static_cast<float>(iz) + 0.5f) * dz + jz,
                        };
                        fp.final_pos = fp.initial_pos;
                        cell_to_piece[grid_id(ix, iy, iz)] = fp.id;
                        scene->pieces.push_back(std::move(fp));
                    }
                }
            }

            // 2. Build breakable 6-neighbor glue constraint graph
            for (uint32_t iy = 0; iy < ny; ++iy) {
                for (uint32_t iz = 0; iz < nz; ++iz) {
                    for (uint32_t ix = 0; ix < nx; ++ix) {
                        const uint32_t a = cell_to_piece[grid_id(ix, iy, iz)];
                        if (a == UINT32_MAX) continue;
                        auto link_neighbor = [&](uint32_t nx_i, uint32_t ny_i, uint32_t nz_i) {
                            if (nx_i >= nx || ny_i >= ny || nz_i >= nz) return;
                            const uint32_t b = cell_to_piece[grid_id(nx_i, ny_i, nz_i)];
                            if (b == UINT32_MAX) return;
                            const float jitter = 0.8f + 0.4f * hash_unit_f32(seed, a * 131u + b, 9u);
                            scene->constraints.push_back({a, b, glue_str * jitter, false});
                        };
                        link_neighbor(ix + 1, iy, iz);
                        link_neighbor(ix, iy + 1, iz);
                        link_neighbor(ix, iy, iz + 1);
                    }
                }
            }

            // 3. Apply impact / blast wave on upper-front corner to create dramatic realistic partial collapse!
            const Vec3f blast_origin{
                base_center.x + bw * 0.25f,
                base_center.y + bh * 0.55f,
                base_center.z + bd * 0.45f,
            };

            const std::size_t n_pieces = scene->pieces.size();
            std::vector<Vec3f> pos(n_pieces);
            std::vector<Vec3f> rot(n_pieces, {0.0f, 0.0f, 0.0f});
            std::vector<Vec3f> vel(n_pieces, {0.0f, 0.0f, 0.0f});
            std::vector<Vec3f> ang_vel(n_pieces, {0.0f, 0.0f, 0.0f});
            for (std::size_t i = 0; i < n_pieces; ++i) pos[i] = scene->pieces[i].initial_pos;

            // Break constraints whose stress exceeds glue_strength_n
            for (auto& c : scene->constraints) {
                const Vec3f mid = (pos[c.piece_a] + pos[c.piece_b]) * 0.5f;
                const Vec3f d = mid - blast_origin;
                const float dist = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
                if (dist < blast_r) {
                    const float falloff = 1.0f - (dist / blast_r);
                    const float stress = blast_force * falloff * falloff;
                    if (stress > c.strength_newtons) {
                        c.broken = true;
                        // Emit secondary rubble debris along broken fracture seam!
                        for (int k = 0; k < 3; ++k) {
                            const uint32_t dsalt = c.piece_a * 97u + c.piece_b * 13u + static_cast<uint32_t>(k);
                            scene->debris_positions.push_back({
                                mid.x + (hash_unit_f32(seed, dsalt, 1u) - 0.5f) * 1.4f,
                                base_center.y + 0.12f,
                                mid.z + (hash_unit_f32(seed, dsalt, 2u) - 0.5f) * 1.4f,
                            });
                        }
                    }
                }
            }

            // Structural connectivity check: any piece still connected to a static anchor via intact glue stays standing!
            std::vector<std::vector<uint32_t>> intact_adj(n_pieces);
            for (const auto& c : scene->constraints) {
                if (!c.broken) {
                    intact_adj[c.piece_a].push_back(c.piece_b);
                    intact_adj[c.piece_b].push_back(c.piece_a);
                }
            }
            std::vector<uint8_t> supported(n_pieces, 0u);
            std::queue<uint32_t> q;
            for (std::size_t i = 0; i < n_pieces; ++i) {
                if (scene->pieces[i].is_static_anchor) {
                    supported[i] = 1u;
                    q.push(static_cast<uint32_t>(i));
                }
            }
            while (!q.empty()) {
                const uint32_t u = q.front();
                q.pop();
                for (uint32_t v : intact_adj[u]) {
                    if (!supported[v]) {
                        supported[v] = 1u;
                        q.push(v);
                    }
                }
            }

            // Initialize blast velocities on all dynamic (unsupported) pieces
            for (std::size_t i = 0; i < n_pieces; ++i) {
                if (supported[i]) continue;
                const Vec3f d = pos[i] - blast_origin;
                const float dist = std::max(0.5f, std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z));
                const float falloff = std::clamp(1.0f - dist / (blast_r * 1.35f), 0.05f, 1.0f);
                const float dv = std::min(18.0f, (blast_force * falloff) / std::max(80.0f, scene->pieces[i].mass_kg * 12.0f));
                vel[i] = {(d.x / dist) * dv, (d.y / dist) * dv + 1.5f * falloff, (d.z / dist) * dv};
                ang_vel[i] = {
                    (hash_unit_f32(seed, static_cast<uint32_t>(i), 21u) - 0.5f) * 4.5f,
                    (hash_unit_f32(seed, static_cast<uint32_t>(i), 22u) - 0.5f) * 4.5f,
                    (hash_unit_f32(seed, static_cast<uint32_t>(i), 23u) - 0.5f) * 4.5f,
                };
            }

            // 4. Deterministic 60Hz RBD stepping + frame cache recording (real Cyphys PhysicsWorld when enabled!)
            scene->frame_transforms.resize(static_cast<std::size_t>(sim_frames) * n_pieces);
            const float dt = scene->dt;
            const float ground_y = base_center.y;

#ifdef SEEDXEL_HAS_CYPHYS
            {
                // Coordinate adapter: Seedxel (Y-up, meters) <-> Cyphys/CySkalyr (left-handed Z-up, cm)
                auto to_cy_pos = [](const Vec3f& p) -> cyskalyr::DVec3 {
                    return {static_cast<double>(p.x) * 100.0, static_cast<double>(p.z) * 100.0, static_cast<double>(p.y) * 100.0};
                };
                auto from_cy_pos = [](const cyskalyr::DVec3& p) -> Vec3f {
                    return {static_cast<float>(p.x * 0.01), static_cast<float>(p.z * 0.01), static_cast<float>(p.y * 0.01)};
                };
                auto to_cy_vec = [](const Vec3f& v) -> cyskalyr::Vec3 {
                    return {v.x * 100.0f, v.z * 100.0f, v.y * 100.0f};
                };
                auto from_cy_vec = [](const cyskalyr::Vec3& v) -> Vec3f {
                    return {v.x * 0.01f, v.z * 0.01f, v.y * 0.01f};
                };
                auto quat_to_euler_sx = [](const cyskalyr::Quat& q) -> Vec3f {
                    const float sinr_cosp = 2.0f * (q.w * q.x + q.y * q.z);
                    const float cosr_cosp = 1.0f - 2.0f * (q.x * q.x + q.y * q.y);
                    const float rx = std::atan2(sinr_cosp, cosr_cosp);
                    const float sinp = std::clamp(2.0f * (q.w * q.y - q.z * q.x), -1.0f, 1.0f);
                    const float rz = std::asin(sinp);
                    const float siny_cosp = 2.0f * (q.w * q.z + q.x * q.y);
                    const float cosy_cosp = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
                    const float ry = std::atan2(siny_cosp, cosy_cosp);
                    return {rx, ry, rz};
                };

                cyphys::PhysicsWorldConfig pcfg;
                pcfg.workerThreads = 1;
                cyphys::PhysicsWorld world(pcfg);

                cyphys::BodyDesc gdesc;
                gdesc.motionType = cyphys::MotionType::Static;
                gdesc.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{50000.0f, 50000.0f, 500.0f});
                gdesc.transform = cyskalyr::WorldRigidTransform(
                    to_cy_pos({base_center.x, ground_y - 5.0f, base_center.z}), cyskalyr::Quat::identity());
                gdesc.material.friction = 0.75f;
                gdesc.material.restitution = 0.15f;
                (void)world.createBody(gdesc);

                std::vector<cyphys::BodyId> body_ids(n_pieces);
                for (std::size_t i = 0; i < n_pieces; ++i) {
                    cyphys::BodyDesc bd;
                    bd.motionType = supported[i] ? cyphys::MotionType::Static : cyphys::MotionType::Dynamic;
                    bd.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{
                        scene->pieces[i].half_extents.x * 100.0f,
                        scene->pieces[i].half_extents.z * 100.0f,
                        scene->pieces[i].half_extents.y * 100.0f,
                    });
                    bd.transform = cyskalyr::WorldRigidTransform(to_cy_pos(pos[i]), cyskalyr::Quat::identity());
                    bd.massOverride = scene->pieces[i].mass_kg;
                    bd.linearVelocity = supported[i] ? cyskalyr::Vec3::zero() : to_cy_vec(vel[i]);
                    bd.angularVelocity = supported[i] ? cyskalyr::Vec3::zero() : cyskalyr::Vec3{ang_vel[i].x, ang_vel[i].z, ang_vel[i].y};
                    bd.material.friction = 0.65f;
                    bd.material.restitution = 0.18f;
                    bd.linearDamping = 0.04f;
                    bd.angularDamping = 0.08f;
                    body_ids[i] = world.createBody(bd);
                }

                for (uint32_t f = 0; f < sim_frames; ++f) {
                    world.step(dt);
                    for (std::size_t i = 0; i < n_pieces; ++i) {
                        if (!supported[i]) {
                            const auto tf = world.getBodyTransform(body_ids[i]);
                            pos[i] = from_cy_pos(tf.translation);
                            rot[i] = quat_to_euler_sx(tf.rotation);
                            vel[i] = from_cy_vec(world.getBodyLinearVelocity(body_ids[i]));
                        }
                        scene->frame_transforms[static_cast<std::size_t>(f) * n_pieces + i] = {pos[i], rot[i]};
                    }
                }
                scene->used_cyphys = true;
            }
#else
            for (uint32_t f = 0; f < sim_frames; ++f) {
                for (std::size_t i = 0; i < n_pieces; ++i) {
                    if (!supported[i]) {
                        vel[i].y -= 9.81f * dt;
                        pos[i] = pos[i] + vel[i] * dt;
                        rot[i] = rot[i] + ang_vel[i] * dt;

                        const float min_y = ground_y + scene->pieces[i].half_extents.y * 0.75f;
                        if (pos[i].y < min_y) {
                            pos[i].y = min_y;
                            if (vel[i].y < 0.0f) vel[i].y = -vel[i].y * 0.22f;
                            vel[i].x *= 0.72f;
                            vel[i].z *= 0.72f;
                            ang_vel[i] = ang_vel[i] * 0.65f;
                            if (std::abs(vel[i].y) < 0.15f) vel[i].y = 0.0f;
                        }
                    }
                    scene->frame_transforms[static_cast<std::size_t>(f) * n_pieces + i] = {pos[i], rot[i]};
                }
            }
#endif

            // 5. Bake final ruins mesh (standing jagged structure + fallen rubble + secondary debris)
            auto m_pos = std::make_shared<std::vector<Vec3f>>();
            auto m_nrm = std::make_shared<std::vector<Vec3f>>();
            auto m_uvs = std::make_shared<std::vector<Vec2f>>();
            auto m_idx = std::make_shared<std::vector<uint32_t>>();

            for (std::size_t i = 0; i < n_pieces; ++i) {
                scene->pieces[i].final_pos = pos[i];
                scene->pieces[i].final_rot_rad = rot[i];
                scene->pieces[i].final_velocity = vel[i];
                const float sp2 = vel[i].x * vel[i].x + vel[i].y * vel[i].y + vel[i].z * vel[i].z;
                scene->pieces[i].is_sleeping = supported[i] || (sp2 < 0.05f);
                append_piece_box(*m_pos, *m_nrm, *m_uvs, *m_idx, pos[i], rot[i], scene->pieces[i].half_extents);
            }
            for (std::size_t d = 0; d < scene->debris_positions.size(); ++d) {
                const float r = 0.12f + 0.18f * hash_unit_f32(seed, static_cast<uint32_t>(d), 41u);
                append_piece_box(*m_pos, *m_nrm, *m_uvs, *m_idx,
                                 scene->debris_positions[d],
                                 {0.3f, static_cast<float>(d) * 0.7f, 0.2f},
                                 {r, r * 0.6f, r * 0.9f});
            }

            auto ruins = std::make_shared<PolyMesh>();
            ruins->positions = m_pos;
            ruins->normals = m_nrm;
            ruins->uvs = m_uvs;
            ruins->indices = m_idx;
            ruins->material_name = "SeedxelRuins_" + mat;
            ruins->residency = BufferResidency::CpuOnly;
            scene->baked_ruins_mesh = ruins;

            res.output = inputs.empty() ? GeometryContainer{} : inputs[0];
            res.output.destruction = std::move(scene);
            res.output.mesh = std::move(ruins);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. physics.drop_to_ground (Physically settle scattered props/boulders onto terrain using Cyphys!)
    registry.register_op({
        "physics.drop_to_ground",
        "Physics",
        "Drops scattered points/props from drop_height_m and settles them physically onto the terrain using Cyphys rigid-body collisions.",
        1,
        1,
        {
            {"drop_height_m", "Drop Height (m)", "Initial lift above terrain before physical drop", 3.5},
            {"sim_steps", "Sim Steps (60 Hz)", "Physics integration steps for settling", int64_t{60}},
            {"prop_radius_m", "Prop Radius (m)", "Collision radius for each settled object", 0.45},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].points || inputs[0].points->count() == 0) {
                res.error = "physics.drop_to_ground requires a non-empty PointCloud on input 0";
                return res;
            }
            const auto& in_pts = *inputs[0].points;
            const float lift = static_cast<float>(std::clamp(param_f64(node, "drop_height_m", 3.5), 0.1, 50.0));
            const uint32_t steps = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "sim_steps", 60), 10, 300));
            const float rad = static_cast<float>(std::clamp(param_f64(node, "prop_radius_m", 0.45), 0.05, 5.0));

            FloatColumnPtr hcol;
            const Heightfield* hf = inputs[0].heightfield.get();
            if (hf && !hf->empty()) {
                hcol = resolve_heightfield_cpu(*hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            }
            auto sample_ground = [&](float wx, float wz) -> float {
                if (!hf || !hcol) return 0.0f;
                const uint32_t gx = static_cast<uint32_t>(std::clamp(wx / hf->world_size_x, 0.0f, 1.0f) * static_cast<float>(hf->width - 1u));
                const uint32_t gy = static_cast<uint32_t>(std::clamp(wz / hf->world_size_z, 0.0f, 1.0f) * static_cast<float>(hf->height - 1u));
                return (*hcol)[static_cast<std::size_t>(gy) * hf->width + gx];
            };

            auto out_pos = std::make_shared<std::vector<Vec3f>>(*in_pts.positions);
            const std::size_t sim_n = std::min<std::size_t>(out_pos->size(), 256u);
            bool used_cyphys = false;

#ifdef SEEDXEL_HAS_CYPHYS
            {
                cyphys::PhysicsWorldConfig pcfg;
                pcfg.workerThreads = 1;
                cyphys::PhysicsWorld world(pcfg);

                std::vector<cyphys::BodyId> bodies;
                bodies.reserve(sim_n);
                for (std::size_t i = 0; i < sim_n; ++i) {
                    const Vec3f& p = (*out_pos)[i];
                    const float gy = sample_ground(p.x, p.z);

                    cyphys::BodyDesc gbd;
                    gbd.motionType = cyphys::MotionType::Static;
                    gbd.shape = std::make_shared<cyphys::BoxShape>(cyskalyr::Vec3{rad * 400.0f, rad * 400.0f, 50.0f});
                    gbd.transform = cyskalyr::WorldRigidTransform(
                        cyskalyr::DVec3{p.x * 100.0, p.z * 100.0, (gy - 0.5) * 100.0}, cyskalyr::Quat::identity());
                    (void)world.createBody(gbd);

                    cyphys::BodyDesc dbd;
                    dbd.motionType = cyphys::MotionType::Dynamic;
                    dbd.shape = std::make_shared<cyphys::SphereShape>(rad * 100.0f);
                    dbd.transform = cyskalyr::WorldRigidTransform(
                        cyskalyr::DVec3{p.x * 100.0, p.z * 100.0, (gy + lift) * 100.0}, cyskalyr::Quat::identity());
                    dbd.massOverride = 15.0f;
                    dbd.material.restitution = 0.12f;
                    dbd.material.friction = 0.7f;
                    bodies.push_back(world.createBody(dbd));
                }
                for (uint32_t s = 0; s < steps; ++s) {
                    world.step(1.0f / 60.0f);
                }
                for (std::size_t i = 0; i < sim_n; ++i) {
                    const auto tf = world.getBodyTransform(bodies[i]);
                    (*out_pos)[i] = {static_cast<float>(tf.translation.x * 0.01),
                                     static_cast<float>(tf.translation.z * 0.01),
                                     static_cast<float>(tf.translation.y * 0.01)};
                }
                used_cyphys = true;
            }
#endif
            for (std::size_t i = used_cyphys ? sim_n : 0u; i < out_pos->size(); ++i) {
                (*out_pos)[i].y = sample_ground((*out_pos)[i].x, (*out_pos)[i].z) + rad;
            }

            auto out_pc = std::make_shared<PointCloud>(in_pts);
            out_pc->positions = std::move(out_pos);
            res.output = inputs[0];
            res.output.points = std::move(out_pc);
            res.output.metadata["drop_to_ground_cyphys"] = used_cyphys ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
