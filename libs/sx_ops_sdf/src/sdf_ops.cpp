#include "sx/ops/sdf_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sx::ops {

namespace {

float smooth_union(float d1, float d2, float k) {
    const float h = std::clamp(0.5f + 0.5f * (d2 - d1) / std::max(1e-4f, k), 0.0f, 1.0f);
    return (d2 + (d1 - d2) * h) - k * h * (1.0f - h);
}

float smooth_subtract(float d_sub, float d_base, float k) {
    const float h = std::clamp(0.5f - 0.5f * (d_base + d_sub) / std::max(1e-4f, k), 0.0f, 1.0f);
    return (d_base + (-d_sub - d_base) * h) + k * h * (1.0f - h);
}

float sd_sphere(const Vec3f& p, const Vec3f& c, float r) {
    const Vec3f d = p - c;
    return std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z) - r;
}

float sd_capsule(const Vec3f& p, const Vec3f& a, const Vec3f& b, float r) {
    const Vec3f pa = p - a;
    const Vec3f ba = b - a;
    const float denom = ba.x * ba.x + ba.y * ba.y + ba.z * ba.z;
    const float h = denom > 1e-6f ? std::clamp((pa.x * ba.x + pa.y * ba.y + pa.z * ba.z) / denom, 0.0f, 1.0f) : 0.0f;
    const Vec3f d = pa - ba * h;
    return std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z) - r;
}

float sd_box(const Vec3f& p, const Vec3f& c, const Vec3f& b) {
    const Vec3f q{std::abs(p.x - c.x) - b.x, std::abs(p.y - c.y) - b.y, std::abs(p.z - c.z) - b.z};
    const float mx = std::max(q.x, 0.0f), my = std::max(q.y, 0.0f), mz = std::max(q.z, 0.0f);
    return std::sqrt(mx * mx + my * my + mz * mz) + std::min(std::max({q.x, q.y, q.z}), 0.0f);
}

float hash3d(int32_t x, int32_t y, int32_t z, uint32_t seed) {
    const uint32_t h = hash_u32(static_cast<uint32_t>(x) * 374761393u ^
                                static_cast<uint32_t>(y) * 668265263u ^
                                static_cast<uint32_t>(z) * 1442695041u ^
                                seed * 2246822519u);
    return static_cast<float>(h & 0x00FFFFFFu) / 16777216.0f * 2.0f - 1.0f;
}

float noise3d(const Vec3f& p, uint32_t seed) {
    const int32_t ix = static_cast<int32_t>(std::floor(p.x));
    const int32_t iy = static_cast<int32_t>(std::floor(p.y));
    const int32_t iz = static_cast<int32_t>(std::floor(p.z));
    const float fx = p.x - static_cast<float>(ix);
    const float fy = p.y - static_cast<float>(iy);
    const float fz = p.z - static_cast<float>(iz);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float uz = fz * fz * (3.0f - 2.0f * fz);

    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    const float c000 = hash3d(ix, iy, iz, seed);
    const float c100 = hash3d(ix + 1, iy, iz, seed);
    const float c010 = hash3d(ix, iy + 1, iz, seed);
    const float c110 = hash3d(ix + 1, iy + 1, iz, seed);
    const float c001 = hash3d(ix, iy, iz + 1, seed);
    const float c101 = hash3d(ix + 1, iy, iz + 1, seed);
    const float c011 = hash3d(ix, iy + 1, iz + 1, seed);
    const float c111 = hash3d(ix + 1, iy + 1, iz + 1, seed);

    const float x00 = lerp(c000, c100, ux);
    const float x10 = lerp(c010, c110, ux);
    const float x01 = lerp(c001, c101, ux);
    const float x11 = lerp(c011, c111, ux);
    return lerp(lerp(x00, x10, uy), lerp(x01, x11, uy), uz);
}

float fbm3d(const Vec3f& p, uint32_t seed) {
    return noise3d(p, seed) * 0.55f +
           noise3d(p * 2.07f, seed + 997u) * 0.30f +
           noise3d(p * 4.13f, seed + 2027u) * 0.15f;
}

float sample_sdf_clamped(const SdfVolume& vol, int32_t x, int32_t y, int32_t z) {
    const uint32_t cx = static_cast<uint32_t>(std::clamp(x, 0, static_cast<int32_t>(vol.dim_x) - 1));
    const uint32_t cy = static_cast<uint32_t>(std::clamp(y, 0, static_cast<int32_t>(vol.dim_y) - 1));
    const uint32_t cz = static_cast<uint32_t>(std::clamp(z, 0, static_cast<int32_t>(vol.dim_z) - 1));
    return vol.values[vol.index(cx, cy, cz)];
}

Vec3f sample_sdf_normal(const SdfVolume& vol, const Vec3f& wp) {
    const float fx = (wp.x - vol.origin.x) / vol.voxel_size_m;
    const float fy = (wp.y - vol.origin.y) / vol.voxel_size_m;
    const float fz = (wp.z - vol.origin.z) / vol.voxel_size_m;
    const int32_t ix = static_cast<int32_t>(std::round(fx));
    const int32_t iy = static_cast<int32_t>(std::round(fy));
    const int32_t iz = static_cast<int32_t>(std::round(fz));
    const float gx = sample_sdf_clamped(vol, ix + 1, iy, iz) - sample_sdf_clamped(vol, ix - 1, iy, iz);
    const float gy = sample_sdf_clamped(vol, ix, iy + 1, iz) - sample_sdf_clamped(vol, ix, iy - 1, iz);
    const float gz = sample_sdf_clamped(vol, ix, iy, iz + 1) - sample_sdf_clamped(vol, ix, iy, iz - 1);
    return normalize({gx, gy, gz});
}

// Watertight Marching Tetrahedra isosurface extraction (zero topological ambiguity / cracks!).
std::shared_ptr<PolyMesh> extract_sdf_mesh(const SdfVolume& vol) {
    auto pos = std::make_shared<std::vector<Vec3f>>();
    auto nrm = std::make_shared<std::vector<Vec3f>>();
    auto uvs = std::make_shared<std::vector<Vec2f>>();
    auto idx = std::make_shared<std::vector<uint32_t>>();

    auto interp = [](const Vec3f& a, const Vec3f& b, float va, float vb) -> Vec3f {
        const float denom = vb - va;
        const float t = (std::abs(denom) > 1e-6f) ? std::clamp(-va / denom, 0.0f, 1.0f) : 0.5f;
        return a + (b - a) * t;
    };

    auto emit_tri = [&](const Vec3f& p0, const Vec3f& p1, const Vec3f& p2) {
        const Vec3f e1 = p1 - p0;
        const Vec3f e2 = p2 - p0;
        const Vec3f fn{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
        const Vec3f n0 = sample_sdf_normal(vol, p0);
        const Vec3f n1 = sample_sdf_normal(vol, p1);
        const Vec3f n2 = sample_sdf_normal(vol, p2);
        const float dot_align = fn.x * n0.x + fn.y * n0.y + fn.z * n0.z;

        const uint32_t base = static_cast<uint32_t>(pos->size());
        if (dot_align >= 0.0f) {
            pos->push_back(p0); pos->push_back(p1); pos->push_back(p2);
            nrm->push_back(n0); nrm->push_back(n1); nrm->push_back(n2);
        } else {
            pos->push_back(p0); pos->push_back(p2); pos->push_back(p1);
            nrm->push_back(n0); nrm->push_back(n2); nrm->push_back(n1);
        }
        uvs->push_back({p0.x * 0.05f, p0.z * 0.05f});
        uvs->push_back({p1.x * 0.05f, p1.z * 0.05f});
        uvs->push_back({p2.x * 0.05f, p2.z * 0.05f});
        idx->push_back(base + 0);
        idx->push_back(base + 1);
        idx->push_back(base + 2);
    };

    auto polygonize_tet = [&](const Vec3f tp[4], const float tv[4]) {
        int inside[4], outside[4];
        int ni = 0, no = 0;
        for (int i = 0; i < 4; ++i) {
            if (tv[i] < 0.0f) inside[ni++] = i;
            else outside[no++] = i;
        }
        if (ni == 0 || ni == 4) return;
        if (ni == 1) {
            const int i0 = inside[0];
            emit_tri(interp(tp[i0], tp[outside[0]], tv[i0], tv[outside[0]]),
                     interp(tp[i0], tp[outside[1]], tv[i0], tv[outside[1]]),
                     interp(tp[i0], tp[outside[2]], tv[i0], tv[outside[2]]));
        } else if (ni == 3) {
            const int o0 = outside[0];
            emit_tri(interp(tp[o0], tp[inside[0]], tv[o0], tv[inside[0]]),
                     interp(tp[o0], tp[inside[2]], tv[o0], tv[inside[2]]),
                     interp(tp[o0], tp[inside[1]], tv[o0], tv[inside[1]]));
        } else { // ni == 2, no == 2 -> quad split into 2 tris
            const Vec3f p00 = interp(tp[inside[0]], tp[outside[0]], tv[inside[0]], tv[outside[0]]);
            const Vec3f p01 = interp(tp[inside[0]], tp[outside[1]], tv[inside[0]], tv[outside[1]]);
            const Vec3f p10 = interp(tp[inside[1]], tp[outside[0]], tv[inside[1]], tv[outside[0]]);
            const Vec3f p11 = interp(tp[inside[1]], tp[outside[1]], tv[inside[1]], tv[outside[1]]);
            emit_tri(p00, p01, p11);
            emit_tri(p00, p11, p10);
        }
    };

    // 6-tetrahedra decomposition of unit cube along main diagonal (0 -> 6)
    static constexpr int kTets[6][4] = {
        {0, 5, 1, 6}, {0, 1, 2, 6}, {0, 2, 3, 6},
        {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6},
    };
    static constexpr int kCorners[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
    };

    for (uint32_t z = 0; z + 1u < vol.dim_z; ++z) {
        for (uint32_t y = 0; y + 1u < vol.dim_y; ++y) {
            for (uint32_t x = 0; x + 1u < vol.dim_x; ++x) {
                Vec3f cp[8];
                float cv[8];
                bool has_neg = false, has_pos = false;
                for (int c = 0; c < 8; ++c) {
                    const uint32_t vx = x + static_cast<uint32_t>(kCorners[c][0]);
                    const uint32_t vy = y + static_cast<uint32_t>(kCorners[c][1]);
                    const uint32_t vz = z + static_cast<uint32_t>(kCorners[c][2]);
                    cv[c] = vol.values[vol.index(vx, vy, vz)];
                    cp[c] = vol.voxel_to_world(static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz));
                    if (cv[c] < 0.0f) has_neg = true;
                    else has_pos = true;
                }
                if (!has_neg || !has_pos) continue;

                for (int t = 0; t < 6; ++t) {
                    const Vec3f tp[4] = {cp[kTets[t][0]], cp[kTets[t][1]], cp[kTets[t][2]], cp[kTets[t][3]]};
                    const float tv[4] = {cv[kTets[t][0]], cv[kTets[t][1]], cv[kTets[t][2]], cv[kTets[t][3]]};
                    polygonize_tet(tp, tv);
                }
            }
        }
    }

    auto mesh = std::make_shared<PolyMesh>();
    mesh->positions = pos;
    mesh->normals = nrm;
    mesh->uvs = uvs;
    mesh->indices = idx;
    mesh->material_name = "SeedxelSdfRock";
    mesh->residency = BufferResidency::CpuOnly;
    return mesh;
}

} // namespace

void register_sdf_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    // 1. sdf.create_cliff_arch (Overhanging cliffs + stone arch + cave opening — impossible in 2.5D heightfields!)
    registry.register_op({
        "sdf.create_cliff_arch",
        "VolumeSDF",
        "Generates a 3D Signed Distance Field volume of an overhanging cliff massif with a natural rock arch and cavern.",
        0,
        1,
        {
            {"resolution", "Voxel Resolution", "Grid resolution per axis (24..96)", int64_t{48}},
            {"size_m", "Domain Size (m)", "Physical cubic span in meters", 60.0},
            {"seed", "Seed", "3D rock noise seed", int64_t{4040}},
            {"rock_noise", "Rock Displacement (m)", "3D multi-octave rock roughness", 3.5},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const uint32_t N = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "resolution", 48), 20, 128));
            const float span = static_cast<float>(std::clamp(param_f64(node, "size_m", 60.0), 10.0, 400.0));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 4040));
            const float noise_amp = static_cast<float>(param_f64(node, "rock_noise", 3.5));

            auto vol = std::make_shared<SdfVolume>();
            vol->dim_x = N;
            vol->dim_y = N;
            vol->dim_z = N;
            vol->voxel_size_m = span / static_cast<float>(N - 1u);
            vol->origin = {-span * 0.5f, 0.0f, -span * 0.5f};
            vol->values.resize(static_cast<std::size_t>(N) * N * N);

            for (uint32_t z = 0; z < N; ++z) {
                for (uint32_t y = 0; y < N; ++y) {
                    for (uint32_t x = 0; x < N; ++x) {
                        const Vec3f p = vol->voxel_to_world(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));

                        // Base terrain slab + two massive cliff pillars + overhead rock bridge arch!
                        const float d_ground = p.y - 6.0f;
                        const float d_pillar_L = sd_capsule(p, {-16.0f, 4.0f, -4.0f}, {-13.0f, 34.0f, 2.0f}, 9.5f);
                        const float d_pillar_R = sd_capsule(p, {16.0f, 4.0f, 4.0f}, {14.0f, 32.0f, -2.0f}, 9.0f);
                        const float d_arch_bridge = sd_capsule(p, {-14.0f, 29.0f, 0.0f}, {14.0f, 28.0f, 0.0f}, 6.2f);
                        const float d_overhang = sd_box(p, {0.0f, 35.0f, -12.0f}, {20.0f, 7.0f, 10.0f});

                        float d = smooth_union(d_ground, d_pillar_L, 4.5f);
                        d = smooth_union(d, d_pillar_R, 4.5f);
                        d = smooth_union(d, d_arch_bridge, 5.0f);
                        d = smooth_union(d, d_overhang, 4.0f);

                        // Carve dramatic cave arch tunnel right beneath the bridge!
                        const float d_tunnel = sd_capsule(p, {0.0f, 13.5f, -26.0f}, {0.0f, 14.0f, 26.0f}, 9.5f);
                        d = smooth_subtract(d_tunnel, d, 3.0f);

                        // 3D geological rock stratification & noise
                        const float strata = std::sin(p.y * 0.55f) * 0.65f;
                        d += (fbm3d(p * 0.085f, seed) * noise_amp + strata);

                        // Keep outer domain boundary strictly positive so mesh closes cleanly
                        if (x == 0 || x + 1 == N || y + 1 == N || z == 0 || z + 1 == N) {
                            d = std::max(d, 1.5f);
                        }
                        vol->values[vol->index(x, y, z)] = d;
                    }
                }
            }

            res.output.sdf = std::move(vol);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. sdf.carve_cave (Smooth CSG subtraction of a winding cavern tunnel through an SdfVolume)
    registry.register_op({
        "sdf.carve_cave",
        "VolumeSDF",
        "Carves a smooth winding 3D cave tunnel through an existing SdfVolume using CSG smooth subtraction.",
        1,
        1,
        {
            {"radius_m", "Cave Radius (m)", "Tunnel radius in meters", 5.5},
            {"smooth_k", "Smoothness", "CSG blend radius", 2.0},
            {"y_height_m", "Cave Elevation (m)", "Tunnel center elevation", 10.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].sdf || inputs[0].sdf->empty()) {
                res.error = "sdf.carve_cave requires an SdfVolume on input 0";
                return res;
            }
            auto vol = std::make_shared<SdfVolume>(*inputs[0].sdf);
            const float r = static_cast<float>(std::max(1.0, param_f64(node, "radius_m", 5.5)));
            const float k = static_cast<float>(std::max(0.1, param_f64(node, "smooth_k", 2.0)));
            const float cy = static_cast<float>(param_f64(node, "y_height_m", 10.0));

            for (uint32_t z = 0; z < vol->dim_z; ++z) {
                for (uint32_t y = 0; y < vol->dim_y; ++y) {
                    for (uint32_t x = 0; x < vol->dim_x; ++x) {
                        const Vec3f p = vol->voxel_to_world(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
                        const float d_cave = sd_capsule(p, {-28.0f, cy, -6.0f}, {28.0f, cy + 4.0f, 8.0f}, r);
                        const float d_chamber = sd_sphere(p, {0.0f, cy + 2.0f, 0.0f}, r * 1.45f);
                        const float d_void = smooth_union(d_cave, d_chamber, 2.5f);
                        const std::size_t idx = vol->index(x, y, z);
                        vol->values[idx] = smooth_subtract(d_void, vol->values[idx], k);
                    }
                }
            }

            res.output = inputs[0];
            res.output.sdf = std::move(vol);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 3. sdf.to_mesh (Watertight Marching Tetrahedra extraction with smooth analytical SDF normals)
    registry.register_op({
        "sdf.to_mesh",
        "VolumeSDF",
        "Extracts a watertight 3D PolyMesh with smooth SDF normals from an SdfVolume (exportable to MeshShade GLB & Unreal).",
        1,
        1,
        {},
        [](const NodeInstance&, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].sdf || inputs[0].sdf->empty()) {
                res.error = "sdf.to_mesh requires an SdfVolume on input 0";
                return res;
            }
            res.output = inputs[0];
            res.output.mesh = extract_sdf_mesh(*inputs[0].sdf);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
