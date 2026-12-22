#include "sx/ops/sdf_ops.hpp"
#include "sx/core/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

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

// Central-difference gradient of the field at a lattice point (not normalised; one-sided at the border).
Vec3f lattice_gradient(const SdfVolume& vol, uint32_t x, uint32_t y, uint32_t z) {
    const int32_t ix = static_cast<int32_t>(x), iy = static_cast<int32_t>(y), iz = static_cast<int32_t>(z);
    return {
        sample_sdf_clamped(vol, ix + 1, iy, iz) - sample_sdf_clamped(vol, ix - 1, iy, iz),
        sample_sdf_clamped(vol, ix, iy + 1, iz) - sample_sdf_clamped(vol, ix, iy - 1, iz),
        sample_sdf_clamped(vol, ix, iy, iz + 1) - sample_sdf_clamped(vol, ix, iy, iz - 1),
    };
}

// True when the volume can be read safely: at least one cell, a value per lattice point, a usable voxel size.
bool sdf_volume_is_valid(const SdfVolume& vol, std::string& why) {
    if (vol.empty()) { why = "the SdfVolume is empty"; return false; }
    const std::size_t expected = static_cast<std::size_t>(vol.dim_x) * vol.dim_y * vol.dim_z;
    if (vol.values.size() < expected) { why = "the SdfVolume has fewer values than dim_x * dim_y * dim_z"; return false; }
    if (!std::isfinite(vol.voxel_size_m) || vol.voxel_size_m <= 0.0f) { why = "the SdfVolume has an invalid voxel size"; return false; }
    if (vol.dim_x > 0x7FFFFFFFu || vol.dim_y > 0x7FFFFFFFu || vol.dim_z > 0x7FFFFFFFu) { why = "the SdfVolume is too large"; return false; }
    return true;
}

// Marching Tetrahedra isosurface extraction (no topological ambiguity, no cracks between cells).
// The mesh is indexed and welded: every crossed lattice edge yields exactly one vertex, shared by all the
// triangles around it, so the surface is closed wherever the solid does not touch the border of the volume.
// Triangles are counter-clockwise seen from the air side (positive values); normals are the field gradient.
//
// The lattice is cut into chunks of slabs that are polygonised independently, then stitched in order. Vertex
// and triangle order is the one of a plain x, y, z traversal, whatever the number of threads.
struct SdfCorner {
    uint32_t x = 0, y = 0, z = 0;
    float v = 0.0f;
    Vec3f p{0.0f, 0.0f, 0.0f};
};

struct SdfMeshChunk {
    static constexpr uint32_t kNone = UINT32_MAX;
    static constexpr std::size_t kCodes = 28; // 0 = the lattice point itself, else 1 + the direction of the edge

    std::vector<Vec3f> pos, nrm;
    std::vector<uint32_t> idx;
    // Vertices that lie in the first lattice plane of the chunk: (plane slot, local id). The previous chunk
    // creates the same ones when a surface touches the plane from below.
    std::vector<std::pair<std::size_t, uint32_t>> bottom;
    // Slot -> local id, for the vertices on edges that start in the current and in the next lattice plane.
    std::vector<uint32_t> plane[2];
};

void extract_sdf_chunk(const SdfVolume& vol, uint32_t z_begin, uint32_t z_end, SdfMeshChunk& out) {
    const std::size_t plane_slots = static_cast<std::size_t>(vol.dim_x) * vol.dim_y * SdfMeshChunk::kCodes;
    out.plane[0].assign(plane_slots, SdfMeshChunk::kNone);
    out.plane[1].assign(plane_slots, SdfMeshChunk::kNone);
    uint32_t z_now = z_begin;

    // One vertex per crossed lattice edge, keyed by the edge (its lower end and its direction), or by the
    // lattice point itself when the surface passes exactly through it.
    auto edge_vertex = [&](const SdfCorner& a, const SdfCorner& b) -> uint32_t {
        const bool a_first = vol.index(a.x, a.y, a.z) <= vol.index(b.x, b.y, b.z);
        const SdfCorner& lo = a_first ? a : b;
        const SdfCorner& hi = a_first ? b : a;
        // Interpolated from the same ordered pair whichever tetrahedron asks: bit-identical position.
        const float denom = hi.v - lo.v;
        const float t = (std::abs(denom) > 1e-6f) ? std::clamp(-lo.v / denom, 0.0f, 1.0f) : 0.5f;
        const SdfCorner& owner = t >= 1.0f ? hi : lo;
        std::size_t code = 0;
        bool in_plane = true; // The whole edge lies in the lattice plane owner.z
        if (t > 0.0f && t < 1.0f) {
            const int dx = static_cast<int>(hi.x) - static_cast<int>(lo.x);
            const int dy = static_cast<int>(hi.y) - static_cast<int>(lo.y);
            const int dz = static_cast<int>(hi.z) - static_cast<int>(lo.z);
            code = static_cast<std::size_t>((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1) + 1);
            in_plane = dz == 0;
        }
        const std::size_t slot = (static_cast<std::size_t>(owner.y) * vol.dim_x + owner.x) * SdfMeshChunk::kCodes + code;
        uint32_t& id = out.plane[owner.z - z_now][slot];
        if (id != SdfMeshChunk::kNone) return id;

        id = static_cast<uint32_t>(out.pos.size());
        const Vec3f g_lo = lattice_gradient(vol, lo.x, lo.y, lo.z);
        const Vec3f g_hi = lattice_gradient(vol, hi.x, hi.y, hi.z);
        Vec3f wp = lo.p + (hi.p - lo.p) * t;
        Vec3f grad = g_lo + (g_hi - g_lo) * t;
        if (t <= 0.0f) { wp = lo.p; grad = g_lo; }
        else if (t >= 1.0f) { wp = hi.p; grad = g_hi; }
        out.pos.push_back(wp);
        out.nrm.push_back(normalize(grad));
        if (in_plane && owner.z == z_begin) out.bottom.emplace_back(slot, id);
        return id;
    };

    // `to_air` points from the solid corners of the tetrahedron to its air corners: the surface inside a
    // tetrahedron is a plane that separates them, so it gives the outward side without sampling the field.
    auto emit_tri = [&](uint32_t i0, uint32_t i1, uint32_t i2, const Vec3f& to_air) {
        if (i0 == i1 || i1 == i2 || i0 == i2) return; // Collapsed on a lattice point
        const Vec3f e1 = out.pos[i1] - out.pos[i0];
        const Vec3f e2 = out.pos[i2] - out.pos[i0];
        const Vec3f fn{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
        const bool flip = (fn.x * to_air.x + fn.y * to_air.y + fn.z * to_air.z) < 0.0f;
        out.idx.push_back(i0);
        out.idx.push_back(flip ? i2 : i1);
        out.idx.push_back(flip ? i1 : i2);
    };

    auto polygonize_tet = [&](const SdfCorner* const tc[4]) {
        int inside[4] = {0, 0, 0, 0}, outside[4] = {0, 0, 0, 0};
        int ni = 0, no = 0;
        Vec3f sum_in{0.0f, 0.0f, 0.0f}, sum_out{0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 4; ++i) {
            if (tc[i]->v < 0.0f) { inside[ni++] = i; sum_in = sum_in + tc[i]->p; }
            else { outside[no++] = i; sum_out = sum_out + tc[i]->p; }
        }
        if (ni == 0 || ni == 4) return;
        const Vec3f to_air = sum_out * (1.0f / static_cast<float>(no)) - sum_in * (1.0f / static_cast<float>(ni));
        // Vertices are created one statement at a time: their ids must not depend on the order in which a
        // compiler evaluates function arguments.
        if (ni == 1) {
            const SdfCorner& c = *tc[inside[0]];
            const uint32_t v0 = edge_vertex(c, *tc[outside[0]]);
            const uint32_t v1 = edge_vertex(c, *tc[outside[1]]);
            const uint32_t v2 = edge_vertex(c, *tc[outside[2]]);
            emit_tri(v0, v1, v2, to_air);
        } else if (ni == 3) {
            const SdfCorner& c = *tc[outside[0]];
            const uint32_t v0 = edge_vertex(c, *tc[inside[0]]);
            const uint32_t v1 = edge_vertex(c, *tc[inside[1]]);
            const uint32_t v2 = edge_vertex(c, *tc[inside[2]]);
            emit_tri(v0, v1, v2, to_air);
        } else { // ni == 2, no == 2 -> quad split into 2 tris
            const uint32_t v00 = edge_vertex(*tc[inside[0]], *tc[outside[0]]);
            const uint32_t v01 = edge_vertex(*tc[inside[0]], *tc[outside[1]]);
            const uint32_t v10 = edge_vertex(*tc[inside[1]], *tc[outside[0]]);
            const uint32_t v11 = edge_vertex(*tc[inside[1]], *tc[outside[1]]);
            emit_tri(v00, v01, v11, to_air);
            emit_tri(v00, v11, v10, to_air);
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

    for (uint32_t z = z_begin; z < z_end; ++z) {
        z_now = z;
        for (uint32_t y = 0; y + 1u < vol.dim_y; ++y) {
            for (uint32_t x = 0; x + 1u < vol.dim_x; ++x) {
                SdfCorner cc[8];
                bool has_neg = false, has_pos = false;
                for (int c = 0; c < 8; ++c) {
                    cc[c].x = x + static_cast<uint32_t>(kCorners[c][0]);
                    cc[c].y = y + static_cast<uint32_t>(kCorners[c][1]);
                    cc[c].z = z + static_cast<uint32_t>(kCorners[c][2]);
                    cc[c].v = vol.values[vol.index(cc[c].x, cc[c].y, cc[c].z)];
                    if (cc[c].v < 0.0f) has_neg = true;
                    else has_pos = true;
                }
                if (!has_neg || !has_pos) continue;
                for (int c = 0; c < 8; ++c) {
                    cc[c].p = vol.voxel_to_world(static_cast<float>(cc[c].x), static_cast<float>(cc[c].y), static_cast<float>(cc[c].z));
                }
                for (int t = 0; t < 6; ++t) {
                    const SdfCorner* const tc[4] = {&cc[kTets[t][0]], &cc[kTets[t][1]], &cc[kTets[t][2]], &cc[kTets[t][3]]};
                    polygonize_tet(tc);
                }
            }
        }
        std::swap(out.plane[0], out.plane[1]);
        if (z + 1u < z_end) std::fill(out.plane[1].begin(), out.plane[1].end(), SdfMeshChunk::kNone);
    }
}

std::shared_ptr<PolyMesh> extract_sdf_mesh(const SdfVolume& vol) {
    auto pos = std::make_shared<std::vector<Vec3f>>();
    auto nrm = std::make_shared<std::vector<Vec3f>>();
    auto uvs = std::make_shared<std::vector<Vec2f>>();
    auto idx = std::make_shared<std::vector<uint32_t>>();

    constexpr std::size_t kSlabs = 8;
    const std::size_t cells_z = vol.dim_z > 1u ? vol.dim_z - 1u : 0u;
    std::vector<SdfMeshChunk> chunks((cells_z + kSlabs - 1u) / kSlabs);
    parallel_for(0, chunks.size(), 1, [&](std::size_t b, std::size_t e) {
        for (std::size_t c = b; c < e; ++c) {
            extract_sdf_chunk(vol, static_cast<uint32_t>(c * kSlabs), static_cast<uint32_t>(std::min(cells_z, (c + 1u) * kSlabs)), chunks[c]);
        }
    });

    std::vector<uint32_t> below; // Slot -> final id, for the plane shared with the previous chunk
    for (SdfMeshChunk& chunk : chunks) {
        std::vector<uint32_t> remap(chunk.pos.size(), SdfMeshChunk::kNone);
        if (!below.empty()) {
            for (const auto& [slot, local] : chunk.bottom) remap[local] = below[slot];
        }
        for (std::size_t i = 0; i < chunk.pos.size(); ++i) {
            if (remap[i] != SdfMeshChunk::kNone) continue;
            remap[i] = static_cast<uint32_t>(pos->size());
            pos->push_back(chunk.pos[i]);
            nrm->push_back(chunk.nrm[i]);
            uvs->push_back({chunk.pos[i].x * 0.05f, chunk.pos[i].z * 0.05f});
        }
        for (const uint32_t i : chunk.idx) idx->push_back(remap[i]);
        // After the last swap, plane[0] holds what starts in the top plane of the chunk.
        below = std::move(chunk.plane[0]);
        for (uint32_t& id : below) {
            if (id != SdfMeshChunk::kNone) id = remap[id];
        }
        chunk = {};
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

    // 1. sdf.create_cliff_arch (Overhanging cliffs + stone arch + cave opening - impossible in 2.5D heightfields!)
    registry.register_op({
        "sdf.create_cliff_arch",
        "VolumeSDF",
        "Generates a 3D Signed Distance Field volume of an overhanging cliff massif with a natural rock arch and cavern. The whole formation (pillars, arch, tunnel, strata and rock noise) scales with size_m; it is designed at the reference size of 60 m. Every boundary sample of the volume is air, so sdf.to_mesh yields a closed surface.",
        0,
        1,
        {
            {"resolution", "Voxel Resolution", "Grid resolution per axis (20..128)", int64_t{48}},
            {"size_m", "Domain Size (m)", "Physical cubic span in meters (10..400); the formation scales with it", 60.0},
            {"seed", "Seed", "3D rock noise seed", int64_t{4040}},
            {"rock_noise", "Rock Displacement (m)", "3D multi-octave rock roughness, in meters at the reference size of 60 m (scales with size_m)", 3.5},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>&, const EvalContext&) -> OpResult {
            OpResult res;
            const uint32_t N = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "resolution", 48), 20, 128));
            const float span = static_cast<float>(std::clamp(param_f64(node, "size_m", 60.0), 10.0, 400.0));
            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 4040));
            const float noise_amp = static_cast<float>(std::clamp(param_f64(node, "rock_noise", 3.5), -50.0, 50.0));
            // The formation is authored for a 60 m domain: it is evaluated in that reference frame and the
            // distances are scaled back, so any size_m gives the same shape (scale == 1 at the default size).
            const float scale = span / 60.0f;
            const float inv_scale = 1.0f / scale;

            auto vol = std::make_shared<SdfVolume>();
            vol->dim_x = N;
            vol->dim_y = N;
            vol->dim_z = N;
            vol->voxel_size_m = span / static_cast<float>(N - 1u);
            vol->origin = {-span * 0.5f, 0.0f, -span * 0.5f};
            vol->values.resize(static_cast<std::size_t>(N) * N * N);

            parallel_for(0, N, 2, [&](std::size_t z_begin, std::size_t z_end) {
            for (uint32_t z = static_cast<uint32_t>(z_begin); z < z_end; ++z) {
                for (uint32_t y = 0; y < N; ++y) {
                    for (uint32_t x = 0; x < N; ++x) {
                        const Vec3f p = vol->voxel_to_world(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)) * inv_scale;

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

                        // Keep the whole outer domain boundary (the floor included) strictly positive so the
                        // mesh closes cleanly
                        if (x == 0 || x + 1 == N || y == 0 || y + 1 == N || z == 0 || z + 1 == N) {
                            d = std::max(d, 1.5f);
                        }
                        vol->values[vol->index(x, y, z)] = d * scale;
                    }
                }
            }
            });

            res.output.sdf = std::move(vol);
            res.output.metadata["sdf_size_m"] = std::to_string(span);
            res.output.metadata["sdf_feature_scale"] = std::to_string(scale);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. sdf.carve_cave (Smooth CSG subtraction of a winding cavern tunnel through an SdfVolume)
    registry.register_op({
        "sdf.carve_cave",
        "VolumeSDF",
        "Carves a smooth winding 3D cave tunnel through an existing SdfVolume using CSG smooth subtraction. The tunnel crosses the volume along X through its centre: its length and sideways drift follow the size of the volume, while radius_m, smooth_k and y_height_m are used as given.",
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
            std::string why;
            if (!sdf_volume_is_valid(*inputs[0].sdf, why)) {
                res.error = "sdf.carve_cave: " + why;
                return res;
            }
            auto vol = std::make_shared<SdfVolume>(*inputs[0].sdf);
            const float r = static_cast<float>(std::clamp(param_f64(node, "radius_m", 5.5), 1.0, 1.0e4));
            const float k = static_cast<float>(std::clamp(param_f64(node, "smooth_k", 2.0), 0.1, 1.0e4));
            const float cy = static_cast<float>(std::clamp(param_f64(node, "y_height_m", 10.0), -1.0e6, 1.0e6));

            // The tunnel is laid out for a 60 m wide volume centred on the origin (what sdf.create_cliff_arch
            // makes by default) and follows the actual horizontal extent and centre of the volume.
            const float span_x = vol->voxel_size_m * static_cast<float>(vol->dim_x - 1u);
            const float span_z = vol->voxel_size_m * static_cast<float>(vol->dim_z - 1u);
            const float ctr_x = vol->origin.x + 0.5f * span_x;
            const float ctr_z = vol->origin.z + 0.5f * span_z;
            const float scale = std::max(span_x, span_z) > 0.0f ? std::max(span_x, span_z) / 60.0f : 1.0f;
            const Vec3f cave_a{ctr_x - 28.0f * scale, cy, ctr_z - 6.0f * scale};
            const Vec3f cave_b{ctr_x + 28.0f * scale, cy + 4.0f * scale, ctr_z + 8.0f * scale};
            const Vec3f chamber_c{ctr_x, cy + 2.0f * scale, ctr_z};
            const float blend_k = 2.5f * scale;

            parallel_for(0, vol->dim_z, 2, [&](std::size_t z_begin, std::size_t z_end) {
            for (uint32_t z = static_cast<uint32_t>(z_begin); z < z_end; ++z) {
                for (uint32_t y = 0; y < vol->dim_y; ++y) {
                    for (uint32_t x = 0; x < vol->dim_x; ++x) {
                        const Vec3f p = vol->voxel_to_world(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
                        const float d_cave = sd_capsule(p, cave_a, cave_b, r);
                        const float d_chamber = sd_sphere(p, chamber_c, r * 1.45f);
                        const float d_void = smooth_union(d_cave, d_chamber, blend_k);
                        const std::size_t idx = vol->index(x, y, z);
                        vol->values[idx] = smooth_subtract(d_void, vol->values[idx], k);
                    }
                }
            }
            });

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
        "Extracts an indexed, welded 3D PolyMesh with smooth SDF-gradient normals from an SdfVolume by Marching Tetrahedra (exportable to MeshShade GLB & Unreal). The surface is closed wherever the solid does not touch the border of the volume.",
        1,
        1,
        {},
        [](const NodeInstance&, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].sdf || inputs[0].sdf->empty()) {
                res.error = "sdf.to_mesh requires an SdfVolume on input 0";
                return res;
            }
            std::string why;
            if (!sdf_volume_is_valid(*inputs[0].sdf, why)) {
                res.error = "sdf.to_mesh: " + why;
                return res;
            }
            res.output = inputs[0];
            res.output.mesh = extract_sdf_mesh(*inputs[0].sdf);
            res.output.metadata["sdf_mesh_vertices"] = std::to_string(res.output.mesh->vertex_count());
            res.output.metadata["sdf_mesh_triangles"] = std::to_string(res.output.mesh->triangle_count());
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
