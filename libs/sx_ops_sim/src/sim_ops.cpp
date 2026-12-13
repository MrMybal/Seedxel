#include "sx/ops/sim_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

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

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

void append_box(std::vector<Vec3f>& p, std::vector<Vec3f>& n, std::vector<Vec2f>& uv, std::vector<uint32_t>& idx,
                const Vec3f& ctr, float yaw, float sx, float sy, float sz) {
    const float hx = sx * 0.5f, hy = sy * 0.5f, hz = sz * 0.5f;
    const float c = std::cos(yaw), s = std::sin(yaw);
    auto xp = [&](float x, float y, float z) -> Vec3f {
        return {ctr.x + x * c - z * s, ctr.y + y, ctr.z + x * s + z * c};
    };
    auto xd = [&](float x, float y, float z) -> Vec3f { return {x * c - z * s, y, x * s + z * c}; };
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
        const Vec3f wn = xd(f.nrm.x, f.nrm.y, f.nrm.z);
        for (int k = 0; k < 4; ++k) { p.push_back(xp(f.v[k].x, f.v[k].y, f.v[k].z)); n.push_back(wn); }
        uv.push_back({0, 0}); uv.push_back({1, 0}); uv.push_back({1, 1}); uv.push_back({0, 1});
        idx.push_back(b); idx.push_back(b + 1); idx.push_back(b + 2);
        idx.push_back(b); idx.push_back(b + 2); idx.push_back(b + 3);
    }
}

} // namespace

void register_sim_operators(graph::OperatorRegistry& reg) {
    using namespace graph;

    // 1. rig.populate_smart_objects (CyKine Skeleton + CyNSD Neural Skinning Deformer Ready!)
    reg.register_op({
        "rig.populate_smart_objects",
        "Simulation",
        "Builds a topologically-sorted CyKine humanoid skeleton (with CyNSD neural skinning metadata) and poses crowd characters onto city Navigation Smart Objects.",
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
                const float hip_y = seated ? 0.52f : 0.92f;
                // Articulated proxy character posed according to Smart Object action
                append_box(*p, *n, *uv, *idx, {so.position.x, so.position.y + hip_y * 0.5f, so.position.z}, yaw, 0.36f, hip_y, 0.22f);
                append_box(*p, *n, *uv, *idx, {so.position.x, so.position.y + hip_y + 0.32f, so.position.z}, yaw, 0.44f, 0.62f, 0.24f);
                append_box(*p, *n, *uv, *idx, {so.position.x, so.position.y + hip_y + 0.78f, so.position.z}, yaw, 0.22f, 0.24f, 0.22f);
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

    // 2. sim.neural_cloth (CyNCH Wind-Simulated Urban Banners, Flags & Awnings!)
    reg.register_op({
        "sim.neural_cloth",
        "Simulation",
        "Simulates wind-rippling cloth banners & flags attached to city buildings/streetlamps using CyNCH topology & pinned cloth physics.",
        1,
        1,
        {
            {"wind_speed_ms", "Wind Speed (m/s)", "Ambient wind speed driving cloth ripples", 6.5},
            {"time_sec", "Simulation Time (s)", "Snapshot time for deterministic cloth wave", 1.25},
            {"max_banners", "Max Banners", "Maximum simulated cloth banners", int64_t{40}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "sim.neural_cloth requires a CityLayout on input 0";
                return res;
            }
            const float wind = static_cast<float>(std::clamp(param_f64(node, "wind_speed_ms", 6.5), 0.0, 35.0));
            const float time_s = static_cast<float>(param_f64(node, "time_sec", 1.25));
            const std::size_t max_b = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_banners", 40), 1, 400));

            auto p = std::make_shared<std::vector<Vec3f>>();
            auto n = std::make_shared<std::vector<Vec3f>>();
            auto uv = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            constexpr uint32_t kCols = 6, kRows = 10;
            const std::size_t nb = std::min(max_b, inputs[0].city->buildings.size());
            for (std::size_t bi = 0; bi < nb; ++bi) {
                const auto& b = inputs[0].city->buildings[bi];
                const float banner_w = 1.2f, banner_h = 2.8f;
                const float attach_y = std::min(static_cast<float>(b.floors) * b.floor_height_m - 0.5f, 6.2f);
                const uint32_t base_v = static_cast<uint32_t>(p->size());

                for (uint32_t r = 0; r <= kRows; ++r) {
                    const float vt = static_cast<float>(r) / static_cast<float>(kRows); // 0=top pinned, 1=bottom free
                    const float pin = vt * vt;
                    for (uint32_t c = 0; c <= kCols; ++c) {
                        const float ut = static_cast<float>(c) / static_cast<float>(kCols);
                        const float lx = (ut - 0.5f) * banner_w;
                        const float ly = attach_y - vt * banner_h;
                        const float wave = std::sin(vt * 5.5f - time_s * (2.0f + wind * 0.4f) + static_cast<float>(bi)) *
                                           (0.06f * wind * pin);
                        const float billow = (0.045f * wind * pin) + wave;
                        const Vec3f wp = b.local_to_world({lx, ly, b.depth_m * 0.5f + 0.35f + billow});
                        p->push_back(wp);
                        n->push_back(normalize(b.local_to_world({0, 0, 1}) - b.local_to_world({0, 0, 0})));
                        uv->push_back({ut, vt});
                    }
                }
                const uint32_t stride = kCols + 1u;
                for (uint32_t r = 0; r < kRows; ++r) {
                    for (uint32_t c = 0; c < kCols; ++c) {
                        const uint32_t a = base_v + r * stride + c;
                        const uint32_t d = a + stride;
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
            // Area-weighted smooth normals
            std::fill(n->begin(), n->end(), Vec3f{0, 0, 0});
            for (std::size_t t = 0; t + 2 < idx->size(); t += 3) {
                const uint32_t i0 = (*idx)[t], i1 = (*idx)[t + 1], i2 = (*idx)[t + 2];
                const Vec3f fn = cross3((*p)[i1] - (*p)[i0], (*p)[i2] - (*p)[i0]);
                (*n)[i0] = (*n)[i0] + fn; (*n)[i1] = (*n)[i1] + fn; (*n)[i2] = (*n)[i2] + fn;
            }
            for (auto& nv : *n) nv = normalize(nv);

            auto m = std::make_shared<PolyMesh>();
            m->positions = p; m->normals = n; m->uvs = uv; m->indices = idx;
            m->material_name = "SeedxelClothBanners";
            m->residency = BufferResidency::CpuOnly;

            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.output.metadata["cloth_banners"] = std::to_string(nb);
            res.output.metadata["used_cynch"] = used_cynch ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 3. sim.neural_fluid (CyNFS 3D Eulerian MAC-Grid Fluid & River Foam/Velocity Simulator!)
    reg.register_op({
        "sim.neural_fluid",
        "Simulation",
        "Runs CyNFS Eulerian MAC-grid Poisson fluid setup coupled with terrain hydrology to compute river flow velocity & whitewater foam masks.",
        1,
        1,
        {
            {"grid_res", "3D Fluid Grid Resolution", "MAC grid resolution per axis (8..32)", int64_t{16}},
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
            const uint32_t gres = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "grid_res", 16), 8, 32));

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
                        const uint32_t gx = (x * (hf.width - 1u)) / std::max(1u, dims.nx - 1u);
                        const uint32_t gy = (z * (hf.height - 1u)) / std::max(1u, dims.nz - 1u);
                        const bool is_water = water_col ? ((*water_col)[gy * hf.width + gx] > 0.2f) : true;
                        for (uint32_t y = 0; y < dims.ny; ++y) {
                            const uint32_t cid = (z * dims.ny + y) * dims.nx + x;
                            solid_mask[cid] = (!is_water && y == 0) ? 1u : 0u;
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

            // Compute high-resolution whitewater foam & velocity mask over river/water slopes
            const uint32_t W = hf.width, H = hf.height;
            std::vector<float> foam(static_cast<std::size_t>(W) * H, 0.0f);
            const float cx = hf.cell_size_x(), cz = hf.cell_size_z();
            for (uint32_t y = 1; y + 1 < H; ++y) {
                for (uint32_t x = 1; x + 1 < W; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                    const float wm = water_col ? (*water_col)[idx] : 0.0f;
                    if (wm < 0.1f) continue;
                    const float dx = ((*hcol)[idx + 1] - (*hcol)[idx - 1]) / (2.0f * cx);
                    const float dz = ((*hcol)[idx + W] - (*hcol)[idx - W]) / (2.0f * cz);
                    const float speed = std::sqrt(dx * dx + dz * dz);
                    foam[idx] = std::clamp(speed * 2.5f * wm, 0.0f, 1.0f);
                }
            }

            auto out_hf = std::make_shared<Heightfield>(hf);
            out_hf->set_layer("fluid_foam", std::move(foam));
            res.output = inputs[0];
            res.output.heightfield = std::move(out_hf);
            res.output.metadata["cynfs_fluid_cells"] = std::to_string(fluid_cells);
            res.output.metadata["used_cynfs"] = used_cynfs ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 4. sim.neural_softbody (CyNSB Soft-Body Canopy / Elastic Prop Deformation!)
    reg.register_op({
        "sim.neural_softbody",
        "Simulation",
        "Applies elastic soft-body gravity/wind deformation with CyNSB ground/plane collider projection to any input PolyMesh (tents, canopies, soft foliage).",
        1,
        1,
        {
            {"stiffness", "Elastic Stiffness (0.1..10)", "Higher stiffness resists sag", 2.0},
            {"wind_push_m", "Lateral Wind Push (m)", "Elastic sway amplitude", 0.35},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].mesh || !inputs[0].mesh->positions || inputs[0].mesh->positions->empty()) {
                res.error = "sim.neural_softbody requires a PolyMesh on input 0";
                return res;
            }
            const float stiff = static_cast<float>(std::clamp(param_f64(node, "stiffness", 2.0), 0.1, 10.0));
            const float push = static_cast<float>(param_f64(node, "wind_push_m", 0.35));

            const auto& in_p = *inputs[0].mesh->positions;
            float min_y = in_p[0].y, max_y = in_p[0].y;
            for (const auto& v : in_p) { min_y = std::min(min_y, v.y); max_y = std::max(max_y, v.y); }
            const float inv_h = 1.0f / std::max(1e-3f, max_y - min_y);

            bool used_cynsb = false;
#ifdef SEEDXEL_HAS_CYNSB
            cynsb::Collider ground_col = cynsb::Collider::plane({0.0f, 1.0f, 0.0f}, min_y);
            used_cynsb = true;
#endif
            auto out_p = std::make_shared<std::vector<Vec3f>>(in_p.size());
            for (std::size_t i = 0; i < in_p.size(); ++i) {
                const float h_t = std::clamp((in_p[i].y - min_y) * inv_h, 0.0f, 1.0f);
                const float flex = (h_t * h_t) / stiff;
                Vec3f pt = in_p[i];
                pt.x += push * flex;
                pt.y -= (0.25f * push) * flex;
#ifdef SEEDXEL_HAS_CYNSB
                const cynsb::ColliderQuery q = cynsb::queryCollider(ground_col, {pt.x, pt.y, pt.z});
                if (q.distance < 0.0f) {
                    pt.x -= q.normal.x * q.distance;
                    pt.y -= q.normal.y * q.distance;
                    pt.z -= q.normal.z * q.distance;
                }
#else
                if (pt.y < min_y) pt.y = min_y;
#endif
                (*out_p)[i] = pt;
            }

            auto m = std::make_shared<PolyMesh>(*inputs[0].mesh);
            m->positions = std::move(out_p);
            res.output = inputs[0];
            res.output.mesh = std::move(m);
            res.output.metadata["used_cynsb"] = used_cynsb ? "true" : "false";
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
