#include "sx/ops/smoke_volume.hpp"

#include "surface_nets.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/parallel.hpp"

#include <algorithm>
#include <cmath>

namespace sx::ops {

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;

bool finite3(const Vec3f& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

float noise3(const Vec3f& p, uint32_t seed) {
    const float fx = std::floor(p.x), fy = std::floor(p.y), fz = std::floor(p.z);
    const auto ix = static_cast<uint32_t>(static_cast<int32_t>(fx));
    const auto iy = static_cast<uint32_t>(static_cast<int32_t>(fy));
    const auto iz = static_cast<uint32_t>(static_cast<int32_t>(fz));
    const auto smooth = [](float t) { return t * t * (3.0f - 2.0f * t); };
    const float tx = smooth(p.x - fx), ty = smooth(p.y - fy), tz = smooth(p.z - fz);
    const auto at = [&](uint32_t dx, uint32_t dy, uint32_t dz) { return hash_unit_f32(seed + (iz + dz) * 0x9e3779b9u, ix + dx, iy + dy); };
    const auto mix = [](float a, float b, float t) { return a + (b - a) * t; };
    return mix(mix(mix(at(0, 0, 0), at(1, 0, 0), tx), mix(at(0, 1, 0), at(1, 1, 0), tx), ty),
               mix(mix(at(0, 0, 1), at(1, 0, 1), tx), mix(at(0, 1, 1), at(1, 1, 1), tx), ty), tz);
}

// Divergence-free swirls that drift with time.
Vec3f swirl(const Vec3f& p, float scale, float time, uint32_t seed) {
    const Vec3f q{p.x / scale, p.y / scale + time * 0.35f, p.z / scale};
    const float e = 0.15f;
    const auto potential = [&](const Vec3f& a) {
        return Vec3f{noise3(a, seed), noise3(a, seed ^ 0x51ed270bu), noise3(a, seed ^ 0x2545f491u)};
    };
    const Vec3f dx = potential({q.x + e, q.y, q.z}) - potential({q.x - e, q.y, q.z});
    const Vec3f dy = potential({q.x, q.y + e, q.z}) - potential({q.x, q.y - e, q.z});
    const Vec3f dz = potential({q.x, q.y, q.z + e}) - potential({q.x, q.y, q.z - e});
    const float k = 1.0f / (2.0f * e);
    return Vec3f{dy.z - dz.y, dz.x - dx.z, dx.y - dy.x} * k;
}

struct Puff { // One blob of smoke at one frame
    Vec3f center;
    float radius;
    float density;
};

} // namespace

float SmokeVolume::sample(std::size_t frame, const Vec3f& world) const {
    if (frame >= frames.size() || nx < 2u || ny < 2u || nz < 2u) return 0.0f;
    const float fx = (world.x - origin.x) / voxel_size_m, fy = (world.y - origin.y) / voxel_size_m, fz = (world.z - origin.z) / voxel_size_m;
    if (!(fx >= 0.0f && fy >= 0.0f && fz >= 0.0f && fx <= static_cast<float>(nx - 1u) && fy <= static_cast<float>(ny - 1u) &&
          fz <= static_cast<float>(nz - 1u))) return 0.0f;
    const uint32_t x = std::min(nx - 2u, static_cast<uint32_t>(fx)), y = std::min(ny - 2u, static_cast<uint32_t>(fy)),
                   z = std::min(nz - 2u, static_cast<uint32_t>(fz));
    const float tx = fx - static_cast<float>(x), ty = fy - static_cast<float>(y), tz = fz - static_cast<float>(z);
    const std::vector<float>& f = frames[frame];
    const auto at = [&](uint32_t i, uint32_t j, uint32_t k) { return f[(static_cast<std::size_t>(k) * ny + j) * nx + i]; };
    const auto mix = [](float a, float b, float t) { return a + (b - a) * t; };
    return mix(mix(mix(at(x, y, z), at(x + 1, y, z), tx), mix(at(x, y + 1, z), at(x + 1, y + 1, z), tx), ty),
               mix(mix(at(x, y, z + 1), at(x + 1, y, z + 1), tx), mix(at(x, y + 1, z + 1), at(x + 1, y + 1, z + 1), tx), ty), tz);
}

SmokeVolume bake_smoke_volume(const std::vector<SmokeEmitter>& emitters, const SmokeVolumeParams& params) {
    SmokeVolume vol;
    const float fps = std::isfinite(params.fps) ? std::clamp(params.fps, 1.0f, 240.0f) : 24.0f;
    const uint32_t frames = std::clamp(params.frame_count, 1u, 2400u);
    const uint32_t longest = std::clamp(params.max_resolution, 8u, 256u);
    const Vec3f wind = finite3(params.wind_ms) ? params.wind_ms : Vec3f{0, 0, 0};
    const float drag = std::max(0.0f, params.drag_per_s);
    vol.fps = fps;

    std::vector<SmokeEmitter> sources;
    for (const SmokeEmitter& e : emitters) {
        if (finite3(e.position) && finite3(e.velocity) && std::isfinite(e.time_s) && std::isfinite(e.duration_s) &&
            std::isfinite(e.radius_m) && std::isfinite(e.amount) && e.radius_m > 0.0f && e.amount > 0.0f) sources.push_back(e);
    }
    if (sources.empty()) return vol;

    // 1. Every source is a handful of puffs that drift, grow and fade. Trajectories are independent.
    constexpr uint32_t kPuffs = 28;
    const std::size_t puff_count = sources.size() * kPuffs;
    std::vector<Puff> puffs(puff_count * frames, Puff{{0, 0, 0}, 0.0f, 0.0f}); // [puff * frames + frame]
    parallel_for(0, puff_count, 16, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const SmokeEmitter& e = sources[i / kPuffs];
            const auto k = static_cast<uint32_t>(i % kPuffs);
            const uint32_t id = hash_u32(params.seed ^ static_cast<uint32_t>(i / kPuffs) * 2654435761u);
            const auto rnd = [&](uint32_t channel) { return hash_unit_f32(id, k, channel); };
            // Directions spread evenly over the sphere, positions inside the source.
            const float up = 1.0f - 2.0f * (static_cast<float>(k) + 0.5f) / static_cast<float>(kPuffs);
            const float around = kTwoPi * (static_cast<float>(k) * 0.61803399f + rnd(1u));
            const float flat = std::sqrt(std::max(0.0f, 1.0f - up * up));
            const Vec3f dir{std::cos(around) * flat, up, std::sin(around) * flat};
            Vec3f p = e.position + dir * (e.radius_m * 0.62f * std::cbrt(rnd(2u)));
            Vec3f v = e.velocity + dir * (params.burst_speed_ms * (0.35f + 0.9f * rnd(3u)));
            const float birth = e.time_s + std::max(0.0f, e.duration_s) * rnd(4u);
            const float r0 = e.radius_m * (0.42f + 0.22f * rnd(5u));
            const float swirl_scale = std::max(0.5f, e.radius_m * 1.6f);

            const float dt_max = 1.0f / 30.0f;
            float t = birth;
            for (uint32_t f = 0; f < frames; ++f) {
                const float frame_t = static_cast<float>(f) / fps;
                if (frame_t < birth) continue;
                while (t < frame_t) {
                    const float dt = std::min(dt_max, frame_t - t);
                    if (dt < 1e-6f) break;
                    const Vec3f air = wind + swirl(p, swirl_scale, t, params.seed ^ 0xa511e9b3u) * params.turbulence_ms;
                    const float follow = 1.0f - std::exp(-drag * dt);
                    v = v + (air - v) * follow;
                    // Smoke mixes with the air as it ages and loses its lift.
                    v.y += params.buoyancy_ms2 * std::exp(-0.6f * (t - birth)) * dt;
                    p = p + v * dt;
                    const float floor_y = params.ground_y + 0.35f * r0;
                    if (p.y < floor_y) {
                        // The downward motion is turned into an outward spread.
                        const float push = std::max(0.0f, -v.y) * 0.6f;
                        const float h = std::sqrt(v.x * v.x + v.z * v.z);
                        const float ox = h > 1e-3f ? v.x / h : dir.x, oz = h > 1e-3f ? v.z / h : dir.z;
                        v = {v.x + ox * push, 0.0f, v.z + oz * push};
                        p.y = floor_y;
                    }
                    t += dt;
                }
                t = frame_t;
                const float age = frame_t - birth;
                const float radius = r0 * std::sqrt(1.0f + 2.2f * std::max(0.0f, params.growth) * age);
                const float thinning = r0 / radius;
                const float fade_in = std::min(1.0f, age * 12.0f + 0.25f);
                Puff& out = puffs[i * frames + f];
                out.center = p;
                out.radius = radius;
                out.density = 0.85f * e.amount * thinning * thinning * std::exp(-std::max(0.0f, params.dissipation_per_s) * age) * fade_in;
                if (!finite3(p) || !std::isfinite(radius) || out.density < 0.004f) out.density = 0.0f;
            }
        }
    });

    // 2. A lattice around everything visible, with an empty border.
    Vec3f lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    for (const Puff& q : puffs) {
        if (q.density <= 0.0f) continue;
        lo = {std::min(lo.x, q.center.x - q.radius), std::min(lo.y, q.center.y - q.radius), std::min(lo.z, q.center.z - q.radius)};
        hi = {std::max(hi.x, q.center.x + q.radius), std::max(hi.y, q.center.y + q.radius), std::max(hi.z, q.center.z + q.radius)};
    }
    if (lo.x > hi.x) return vol; // Nothing starts before the last frame
    lo.y = std::max(lo.y, std::min(params.ground_y, hi.y));
    const Vec3f size = hi - lo;
    const float h = std::max(1e-3f, std::max({size.x, size.y, size.z}) / static_cast<float>(longest - 3u));
    const auto cells = [&](float s) { return std::clamp(static_cast<uint32_t>(std::ceil(s / h)) + 3u, 4u, longest); };
    vol.voxel_size_m = h;
    vol.nx = cells(size.x);
    vol.ny = cells(size.y);
    vol.nz = cells(size.z);
    vol.origin = lo - Vec3f{h, h, h};
    vol.frames.assign(frames, {});

    // 3. Density: smooth kernels broken up by noise that moves with the clouds.
    const uint32_t nx = vol.nx, ny = vol.ny, nz = vol.nz;
    double mean_radius = 0.0;
    for (const SmokeEmitter& e : sources) mean_radius += e.radius_m;
    const float detail = 1.0f / static_cast<float>(mean_radius / static_cast<double>(sources.size()));
    parallel_for(0, frames, 1, [&](std::size_t begin, std::size_t end) {
        for (std::size_t f = begin; f < end; ++f) {
            std::vector<float>& grid = vol.frames[f];
            grid.assign(vol.voxel_count(), 0.0f);
            for (std::size_t i = 0; i < puff_count; ++i) {
                const Puff& q = puffs[i * frames + f];
                if (q.density <= 0.0f) continue;
                // Never thinner than the lattice can show.
                const float r = std::max(q.radius, 1.2f * h);
                const Vec3f c = (q.center - vol.origin) * (1.0f / h);
                const float rc = r / h;
                const auto range = [&](float m, uint32_t n, uint32_t& a, uint32_t& b) {
                    a = static_cast<uint32_t>(std::clamp(std::ceil(m - rc), 1.0f, static_cast<float>(n - 1u)));
                    b = static_cast<uint32_t>(std::clamp(std::floor(m + rc) + 1.0f, 1.0f, static_cast<float>(n - 1u)));
                };
                uint32_t x0, x1, y0, y1, z0, z1;
                range(c.x, nx, x0, x1);
                range(c.y, ny, y0, y1);
                range(c.z, nz, z0, z1);
                const float inv = 1.0f / (rc * rc);
                for (uint32_t z = z0; z < z1; ++z) {
                    for (uint32_t y = y0; y < y1; ++y) {
                        const float dy = static_cast<float>(y) - c.y, dz = static_cast<float>(z) - c.z;
                        const float yz = (dy * dy + dz * dz) * inv;
                        if (yz >= 1.0f) continue;
                        float* row = grid.data() + (static_cast<std::size_t>(z) * ny + y) * nx;
                        for (uint32_t x = x0; x < x1; ++x) {
                            const float dx = static_cast<float>(x) - c.x;
                            const float k = 1.0f - (dx * dx * inv + yz);
                            if (k > 0.0f) row[x] += q.density * k * k;
                        }
                    }
                }
            }
            const float time = static_cast<float>(f) / fps;
            for (uint32_t z = 1; z + 1u < nz; ++z) {
                for (uint32_t y = 1; y + 1u < ny; ++y) {
                    for (uint32_t x = 1; x + 1u < nx; ++x) {
                        float& d = grid[(static_cast<std::size_t>(z) * ny + y) * nx + x];
                        if (d <= 0.0f) continue;
                        const Vec3f w = vol.origin + Vec3f{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)} * h - wind * time;
                        const float billow = noise3(w * (1.3f * detail), params.seed ^ 0x6b43a9b5u) * 0.65f + noise3(w * (2.9f * detail), params.seed ^ 0x3c6ef372u) * 0.35f;
                        // Thin borders are eaten away, the heart stays full.
                        d = std::max(0.0f, d * (0.55f + 0.9f * billow) - 0.05f * (1.0f - billow));
                    }
                }
            }
        }
    });
    return vol;
}

std::shared_ptr<const PolyMesh> smoke_volume_mesh(const SmokeVolume& volume, std::size_t frame, float iso, const Vec3f& color) {
    auto pos = std::make_shared<std::vector<Vec3f>>();
    auto nrm = std::make_shared<std::vector<Vec3f>>();
    auto uv = std::make_shared<std::vector<Vec2f>>();
    auto idx = std::make_shared<std::vector<uint32_t>>();
    if (frame < volume.frames.size() && volume.nx >= 4u && volume.ny >= 4u && volume.nz >= 4u && iso > 0.0f) {
        extract_surface_nets_mesh(volume.frames[frame], volume.nx, volume.ny, volume.nz, iso, volume.origin, volume.voxel_size_m,
                                  *pos, *nrm, *uv, *idx);
    }
    auto mesh = std::make_shared<PolyMesh>();
    mesh->colors = std::make_shared<std::vector<Vec3f>>(pos->size(), color);
    mesh->positions = std::move(pos);
    mesh->normals = std::move(nrm);
    mesh->uvs = std::move(uv);
    mesh->indices = std::move(idx);
    mesh->material_name = "SeedxelSmoke";
    mesh->residency = BufferResidency::CpuOnly;
    return mesh;
}

} // namespace sx::ops
