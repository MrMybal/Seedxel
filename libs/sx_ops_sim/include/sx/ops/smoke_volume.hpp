#pragma once

#include "sx/core/geometry.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sx::ops {

// A source of smoke or dust, typically one impact, one collapsing storey or one fire.
struct SmokeEmitter {
    Vec3f position{0.0f, 0.0f, 0.0f};  // World space, metres
    float time_s = 0.0f;               // Start of the emission
    float duration_s = 0.4f;           // 0 = everything at once
    float radius_m = 2.0f;             // Size of the source; the cloud first fills about this radius
    float amount = 1.0f;               // 1 = an opaque cloud of radius radius_m, scales the density
    Vec3f velocity{0.0f, 0.0f, 0.0f};  // Mean initial velocity, added to the outward burst
};

struct SmokeVolumeParams {
    float fps = 24.0f;
    uint32_t frame_count = 72;         // Frame f is the state at f / fps seconds
    uint32_t max_resolution = 64;      // Voxels along the longest side of the volume, 8..256
    Vec3f wind_ms{0.0f, 0.0f, 0.0f};
    float burst_speed_ms = 5.0f;       // Outward speed of the cloud when it leaves the source, slowed by drag
    float buoyancy_ms2 = 0.0f;         // > 0: hot smoke rises, < 0: heavy dust falls back
    float drag_per_s = 1.8f;           // How fast the cloud takes the speed of the wind
    float growth = 1.0f;               // Diffusion: the cloud radius grows as the square root of its age
    float dissipation_per_s = 0.25f;   // Share of the smoke lost each second
    float turbulence_ms = 1.2f;        // Speed of the swirls
    float ground_y = 0.0f;             // The cloud spreads over this plane instead of crossing it
    uint32_t seed = 1;
};

// One dense density grid per frame, all on the same lattice.
struct SmokeVolume {
    uint32_t nx = 0, ny = 0, nz = 0;
    Vec3f origin{0.0f, 0.0f, 0.0f};    // World position of the centre of voxel (0, 0, 0)
    float voxel_size_m = 1.0f;
    float fps = 24.0f;
    std::vector<std::vector<float>> frames; // [frame][(z * ny + y) * nx + x], 0 = clear air, about 1 = opaque

    bool empty() const { return frames.empty() || nx == 0; }
    std::size_t voxel_count() const { return static_cast<std::size_t>(nx) * ny * nz; }
    // Trilinear density at a world position, 0 outside the volume.
    float sample(std::size_t frame, const Vec3f& world) const;
};

// Bakes the smoke of every emitter over frame_count frames. The volume is sized to contain the clouds during the
// whole clip and its border voxels are always empty. The result depends only on the arguments, not on the number
// of threads. Emitters with a non-finite, zero or negative radius or amount are ignored; without any usable
// emitter the volume is empty.
SmokeVolume bake_smoke_volume(const std::vector<SmokeEmitter>& emitters, const SmokeVolumeParams& params = {});

// Surface where the density of a frame equals `iso`, for renderers and exporters that only draw meshes. The colour
// of every vertex is `color`. An empty mesh (never null) when the frame does not exist or has no smoke.
std::shared_ptr<const PolyMesh> smoke_volume_mesh(const SmokeVolume& volume,
                                                  std::size_t frame,
                                                  float iso = 0.12f,
                                                  const Vec3f& color = {0.52f, 0.48f, 0.43f});

} // namespace sx::ops
