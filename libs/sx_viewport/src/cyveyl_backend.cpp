#include "viewport_internal.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/runtime.hpp"
#include "sx/gpu/gpu_device.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

#ifdef SEEDXEL_HAS_CYVEYL
#include <volk.h>
#include <cyprisme/cook/CookJobs.h>
#include <cyprisme/cook/Cooker.h>
#include <cyveyl/Cyveyl.h>
#include <cyveyl/interop/VulkanInterop.h>
#include <cyveyl/scene/TextureManager.h>
#endif

namespace sx::viewport::detail {

#ifdef SEEDXEL_HAS_CYVEYL

namespace {

// Seedxel (right-handed, Y up, metres) -> Cyveyl (left-handed, Z up, centimetres): Y and Z are exchanged. The
// change of handedness is what keeps the image from being mirrored; triangles are re-oriented to match.
constexpr float kMetersToCm = 100.0f;

inline cyskalyr::Vec3 to_cy_pos_f32(float x, float y, float z) {
    return {x * kMetersToCm, z * kMetersToCm, y * kMetersToCm};
}
inline cyskalyr::DVec3 to_cy_pos_f64(const Vec3f& p) {
    return {static_cast<double>(p.x) * 100.0, static_cast<double>(p.z) * 100.0, static_cast<double>(p.y) * 100.0};
}
inline cyskalyr::Vec3 to_cy_dir(float x, float y, float z) {
    const float l = std::sqrt(x * x + y * y + z * z);
    if (l <= 1e-6f) return {0.0f, 0.0f, 1.0f};
    return {x / l, z / l, y / l};
}

// Orientation of an instance in Cyveyl axes: tilt about X, then about the old Z, then the yaw.
cyskalyr::Quat to_cy_rotation(const InstanceData& d) {
    struct Q { float x, y, z, w; };
    const auto mul = [](const Q& a, const Q& b) {
        return Q{a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                 a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
    };
    const auto half = [](float angle) { return std::pair{std::sin(angle * 0.5f), std::cos(angle * 0.5f)}; };
    const auto [sx, cx] = half(-d.tilt_x);
    const auto [sy, cy] = half(-d.tilt_z);
    const auto [sz, cz] = half(d.yaw);
    const Q q = mul(Q{0.0f, 0.0f, sz, cz}, mul(Q{0.0f, sy, 0.0f, cy}, Q{sx, 0.0f, 0.0f, cx}));
    cyskalyr::Quat out = cyskalyr::Quat::identity();
    out.x = q.x; out.y = q.y; out.z = q.z; out.w = q.w;
    return out;
}

inline uint8_t to_u8(float v) {
    return static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
}

inline float hash2(int x, int y, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u ^ static_cast<uint32_t>(y) * 668265263u ^ (seed * 1597334677u);
    h = (h ^ (h >> 13)) * 1274126177u;
    return static_cast<float>((h ^ (h >> 16)) & 0x00FFFFFFu) / 16777215.0f;
}

float tile_fbm(float u, float v, int period, uint32_t seed) {
    auto snoise = [&](float x, float y, int p, uint32_t s) {
        const int ix = static_cast<int>(std::floor(x));
        const int iy = static_cast<int>(std::floor(y));
        const float fx = x - static_cast<float>(ix);
        const float fy = y - static_cast<float>(iy);
        const float sx = fx * fx * (3.0f - 2.0f * fx);
        const float sy = fy * fy * (3.0f - 2.0f * fy);
        auto w = [&](int a) { int r = a % p; return r < 0 ? r + p : r; };
        const float a = hash2(w(ix), w(iy), s);
        const float b = hash2(w(ix + 1), w(iy), s);
        const float c = hash2(w(ix), w(iy + 1), s);
        const float d = hash2(w(ix + 1), w(iy + 1), s);
        const float x0 = a + (b - a) * sx;
        const float x1 = c + (d - c) * sx;
        return x0 + (x1 - x0) * sy;
    };
    return 0.55f * snoise(u * static_cast<float>(period), v * static_cast<float>(period), period, seed) +
           0.30f * snoise(u * static_cast<float>(period * 2), v * static_cast<float>(period * 2), period * 2, seed + 17u) +
           0.15f * snoise(u * static_cast<float>(period * 4), v * static_cast<float>(period * 4), period * 4, seed + 43u);
}

// Generates a seamless tileable Albedo (RGBA8) + Tangent-Space Normal (RGBA8) pair for OpenPBR materials!
void synth_pbr_tile(const std::string& kind, uint32_t sz, std::vector<uint8_t>& albedo, std::vector<uint8_t>& normal) {
    albedo.resize(static_cast<std::size_t>(sz) * sz * 4u);
    normal.resize(static_cast<std::size_t>(sz) * sz * 4u);
    std::vector<float> hmap(static_cast<std::size_t>(sz) * sz, 0.5f);

    for (uint32_t y = 0; y < sz; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(sz);
        for (uint32_t x = 0; x < sz; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(sz);
            const std::size_t idx = static_cast<std::size_t>(y) * sz + x;
            const std::size_t o = idx * 4u;
            const float n1 = tile_fbm(u, v, 8, 101u);
            const float n2 = tile_fbm(u, v, 24, 307u);

            float r = 1.0f, g = 1.0f, b = 1.0f, h = 0.5f;
            if (kind == "asphalt") {
                const float grain = 0.80f + 0.34f * n2;
                const float blotch = 0.88f + 0.22f * n1;
                r = g = b = grain * blotch;
                h = 0.45f + 0.35f * n2 + 0.15f * n1;
            } else if (kind == "sidewalk") {
                const float gx = std::fmod(u * 8.0f, 1.0f);
                const float gy = std::fmod(v * 8.0f, 1.0f);
                const bool seam = (gx < 0.045f || gy < 0.045f);
                const float tile_tint = 0.88f + 0.18f * hash2(static_cast<int>(u * 8.0f), static_cast<int>(v * 8.0f), 71u);
                const float val = seam ? 0.58f : (tile_tint * (0.90f + 0.16f * n2));
                r = val; g = val * 0.99f; b = val * 0.96f;
                h = seam ? 0.15f : (0.72f + 0.18f * n2);
            } else if (kind == "roof") {
                const float sx = std::fmod(u * 14.0f, 1.0f);
                const float sy = std::fmod(v * 10.0f, 1.0f);
                const bool ridge = (sx < 0.10f);
                const bool overlap = (sy < 0.08f);
                const float val = (ridge ? 0.78f : (overlap ? 0.72f : 0.96f)) * (0.88f + 0.20f * n2);
                r = g = b = val;
                h = ridge ? 0.85f : (overlap ? 0.30f : (0.60f + 0.12f * n2));
            } else if (kind == "concrete_fracture") {
                const float val = 0.78f + 0.34f * n1 * 0.65f + 0.20f * n2;
                r = val; g = val * 0.99f; b = val * 0.97f;
                h = 0.25f + 0.55f * n1 + 0.20f * n2;
            } else { // foliage
                const float leaf = 0.72f + 0.48f * n2;
                r = leaf * 0.95f; g = leaf; b = leaf * 0.92f;
                h = 0.30f + 0.65f * n2;
            }
            albedo[o + 0] = to_u8(r);
            albedo[o + 1] = to_u8(g);
            albedo[o + 2] = to_u8(b);
            albedo[o + 3] = 255u;
            hmap[idx] = h;
        }
    }

    const float bump = (kind == "concrete_fracture") ? 4.2f : 3.0f;
    for (uint32_t y = 0; y < sz; ++y) {
        const uint32_t ym = (y + sz - 1u) % sz, yp = (y + 1u) % sz;
        for (uint32_t x = 0; x < sz; ++x) {
            const uint32_t xm = (x + sz - 1u) % sz, xp = (x + 1u) % sz;
            const float dx = (hmap[static_cast<std::size_t>(y) * sz + xp] - hmap[static_cast<std::size_t>(y) * sz + xm]) * bump;
            const float dy = (hmap[static_cast<std::size_t>(yp) * sz + x] - hmap[static_cast<std::size_t>(ym) * sz + x]) * bump;
            const float il = 1.0f / std::sqrt(dx * dx + dy * dy + 1.0f);
            const std::size_t o = (static_cast<std::size_t>(y) * sz + x) * 4u;
            normal[o + 0] = to_u8((-dx * il) * 0.5f + 0.5f);
            normal[o + 1] = to_u8((-dy * il) * 0.5f + 0.5f);
            normal[o + 2] = to_u8((il) * 0.5f + 0.5f);
            normal[o + 3] = 255u;
        }
    }
}

// Facade tile: 8 bays by 16 storeys of the window grid that viewport_3d.slang draws procedurally.
constexpr uint32_t kFacadeBays = 8, kFacadeFloors = 16, kFacadeCell = 64;
constexpr float kFloorHeight = 3.2f, kMasonryBay = 3.2f, kGlassBay = 2.2f;
// Period of the centre line dashes along a road, in metres.
constexpr float kDashPeriod = 1.0f / 0.15f;

struct FacadePixels {
    std::vector<uint8_t> albedo, normal, orm;
    std::array<std::vector<uint8_t>, 3> emissive; // day, sunset, night; scaled by kFacadeGlow
};
constexpr float kFacadeGlow = 4.0f;

inline uint8_t to_srgb8(float linear) {
    return to_u8(std::pow(std::clamp(linear, 0.0f, 1.0f), 1.0f / 2.2f));
}

inline float smooth(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

void normals_from_heights(const std::vector<float>& heights, uint32_t w, uint32_t h, float bump, std::vector<uint8_t>& out) {
    out.resize(static_cast<std::size_t>(w) * h * 4u);
    for (uint32_t y = 0; y < h; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * w;
        const std::size_t above = static_cast<std::size_t>((y + h - 1u) % h) * w, below = static_cast<std::size_t>((y + 1u) % h) * w;
        for (uint32_t x = 0; x < w; ++x) {
            const float dx = (heights[row + (x + 1u) % w] - heights[row + (x + w - 1u) % w]) * bump;
            const float dy = (heights[below + x] - heights[above + x]) * bump;
            const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + 1.0f);
            uint8_t* o = out.data() + (row + x) * 4u;
            o[0] = to_u8(-dx * inv * 0.5f + 0.5f);
            o[1] = to_u8(-dy * inv * 0.5f + 0.5f);
            o[2] = to_u8(inv * 0.5f + 0.5f);
            o[3] = 255u;
        }
    }
}

FacadePixels synth_facade(bool glass) {
    const uint32_t W = kFacadeBays * kFacadeCell, H = kFacadeFloors * kFacadeCell;
    const std::size_t count = static_cast<std::size_t>(W) * H;
    FacadePixels out;
    out.albedo.resize(count * 4u);
    out.orm.resize(count * 4u);
    for (auto& e : out.emissive) e.resize(count * 4u);
    std::vector<float> heights(count, 0.5f);
    parallel_for(0, H, 32, [&](std::size_t first, std::size_t last) {
        for (std::size_t y = first; y < last; ++y) {
            const auto floor = static_cast<uint32_t>(y / kFacadeCell);
            const float fy = (static_cast<float>(y % kFacadeCell) + 0.5f) / static_cast<float>(kFacadeCell);
            for (uint32_t x = 0; x < W; ++x) {
                const uint32_t bay = x / kFacadeCell;
                const float fx = (static_cast<float>(x % kFacadeCell) + 0.5f) / static_cast<float>(kFacadeCell);
                const float cell = hash_unit_f32(911u, floor * kFacadeBays + bay, glass ? 1u : 2u);
                const float temper = hash_unit_f32(911u, floor * kFacadeBays + bay, glass ? 3u : 4u);
                const float grain = tile_fbm(static_cast<float>(x) / static_cast<float>(W),
                                             static_cast<float>(y) / static_cast<float>(H), 32, 211u);
                const float lit_rgb[3] = {temper > 0.65f ? 0.85f : (temper > 0.25f ? 1.15f : 1.25f),
                                          temper > 0.65f ? 0.94f : (temper > 0.25f ? 0.82f : 0.62f),
                                          temper > 0.65f ? 1.12f : (temper > 0.25f ? 0.42f : 0.24f)};
                const float slats = temper > 0.58f && std::fmod(fy * 11.0f, 1.0f) < 0.42f
                                        ? 1.0f - 0.45f * smooth(0.42f, 0.85f, fy) : 1.0f;
                const float room = (0.42f + 0.76f * smooth(0.24f, 0.78f, fy)) * (0.74f + 0.38f * fx) * slats;

                float rgb[3], rough, metal, window, relief;
                std::array<float, 3> threshold, power;
                if (glass) {
                    const bool frame = fx >= 0.89f || fx <= 0.07f || fy <= 0.20f || fy >= 0.95f;
                    const float pane[3] = {0.08f + 0.10f * cell, 0.14f + 0.12f * cell, 0.22f + 0.12f * cell};
                    for (int k = 0; k < 3; ++k) rgb[k] = frame ? 0.14f * (0.85f + 0.3f * grain) : pane[k];
                    rough = frame ? 0.48f : 0.07f;
                    metal = frame ? 0.72f : 0.25f;
                    window = frame ? 0.0f : smooth(0.20f, 0.68f, fy);
                    relief = frame ? 0.8f : 0.35f;
                    threshold = {0.72f, 0.56f, 0.40f};
                    power = {0.30f, 0.88f, 1.85f};
                } else {
                    const bool ground = floor == 0;
                    const float mx = ground ? 0.13f : 0.21f, bottom = ground ? 0.10f : 0.26f, top = ground ? 0.85f : 0.82f;
                    const auto inside = [&](float grow) {
                        return fx >= mx - grow && fx <= 1.0f - mx + grow && fy >= bottom - grow && fy <= top + grow;
                    };
                    const bool open = inside(0.0f), frame = !open && inside(0.05f), cornice = fy >= 0.91f;
                    float wall = (0.84f + 0.28f * grain) * (0.92f + 0.08f * std::sin(fy * kFloorHeight * 16.0f));
                    if (ground) wall *= 0.62f;
                    if (cornice) wall *= 1.18f;
                    if (frame) wall *= 0.58f;
                    const float pane[3] = {0.05f + 0.12f * cell, 0.08f + 0.14f * cell, 0.13f + 0.15f * cell};
                    for (int k = 0; k < 3; ++k) rgb[k] = open ? pane[k] : wall;
                    rough = open ? 0.09f : 0.84f;
                    metal = 0.0f;
                    window = open ? 1.0f : 0.0f;
                    relief = open ? 0.25f : (frame ? 0.55f : (cornice ? 0.95f : 0.75f + 0.1f * grain));
                    threshold = {0.74f, 0.58f, ground ? 0.24f : 0.46f};
                    power = {ground ? 0.42f : 0.22f, 0.80f, ground ? 2.45f : 1.55f};
                }
                const std::size_t i = y * W + x, o = i * 4u;
                heights[i] = relief;
                for (int k = 0; k < 3; ++k) out.albedo[o + k] = to_srgb8(rgb[k]);
                out.albedo[o + 3] = 255u;
                out.orm[o] = 255u;
                out.orm[o + 1] = to_u8(rough);
                out.orm[o + 2] = to_u8(metal);
                out.orm[o + 3] = 255u;
                for (std::size_t mood = 0; mood < 3; ++mood) {
                    const float light = cell >= threshold[mood] ? window * power[mood] * room / kFacadeGlow : 0.0f;
                    for (int k = 0; k < 3; ++k) out.emissive[mood][o + k] = to_srgb8(lit_rgb[k] * light);
                    out.emissive[mood][o + 3] = 255u;
                }
            }
        }
    });
    normals_from_heights(heights, W, H, 2.4f, out.normal);
    return out;
}

// One road tile: u runs across the carriageway, v along it over one dash period.
void synth_road(uint32_t size, std::vector<uint8_t>& albedo, std::vector<uint8_t>& normal, std::vector<uint8_t>& orm) {
    const std::size_t count = static_cast<std::size_t>(size) * size;
    albedo.resize(count * 4u);
    orm.resize(count * 4u);
    std::vector<float> heights(count, 0.5f);
    for (uint32_t y = 0; y < size; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(size);
        for (uint32_t x = 0; x < size; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(size);
            const float grain = tile_fbm(u, v, 24, 307u), wear = tile_fbm(u, v, 3, 101u);
            const float across = std::abs(u - 0.5f);
            const float track = std::exp(-std::pow((across - 0.22f) * 8.0f, 2.0f));
            const float centre = v >= 0.42f ? 1.0f - smooth(0.011f, 0.020f, across) : 0.0f;
            const float edge = smooth(0.415f, 0.432f, across) * (1.0f - smooth(0.452f, 0.470f, across));
            const float asphalt[3] = {0.026f, 0.029f, 0.036f}, yellow[3] = {0.76f, 0.62f, 0.16f}, white[3] = {0.74f, 0.75f, 0.78f};
            const std::size_t i = static_cast<std::size_t>(y) * size + x, o = i * 4u;
            for (int k = 0; k < 3; ++k) {
                float c = asphalt[k] * (0.76f + 0.48f * grain) * (0.88f + 0.24f * wear) * (1.0f - 0.18f * track);
                c += (yellow[k] - c) * centre * 0.88f;
                c += (white[k] - c) * edge * 0.82f;
                albedo[o + k] = to_srgb8(c);
            }
            albedo[o + 3] = 255u;
            orm[o] = 255u;
            orm[o + 1] = to_u8(0.72f - 0.18f * track);
            orm[o + 2] = 0u;
            orm[o + 3] = 255u;
            heights[i] = 0.4f + 0.3f * grain;
        }
    }
    normals_from_heights(heights, size, size, 1.6f, normal);
}

struct PbrTexPair {
    uint32_t albedo_idx = cyveyl::kInvalidBindlessIndex;
    uint32_t normal_idx = cyveyl::kInvalidBindlessIndex;
    uint32_t orm_idx = cyveyl::kInvalidBindlessIndex;
    std::array<uint32_t, 3> emissive_idx{cyveyl::kInvalidBindlessIndex, cyveyl::kInvalidBindlessIndex,
                                         cyveyl::kInvalidBindlessIndex}; // per time of day
};

struct CachedIblMood {
    cyveyl::scene::TextureAssetHandle env_h{};
    cyveyl::renderer::IblEnvironmentSet ibl{};
    bool valid = false;
};

// The volk globals point to Cyveyl's device inside this scope and to the caller's one again afterwards.
class VolkScope {
public:
    VolkScope() : lock_(gpu::volk_mutex()), instance_(volkGetLoadedInstance()), device_(volkGetLoadedDevice()) {}
    ~VolkScope() {
        volkLoadInstance(instance_);
        if (instance_ != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) volkLoadDevice(device_);
    }
    VolkScope(const VolkScope&) = delete;
    VolkScope& operator=(const VolkScope&) = delete;

private:
    std::lock_guard<std::mutex> lock_;
    VkInstance instance_;
    VkDevice device_;
};

struct CyveylRuntime {
    std::mutex mtx;
    std::unique_ptr<cyveyl::rhi::Device> device;
    std::unique_ptr<cyveyl::shader::ShaderSystem> shader_sys;
    std::unique_ptr<cyveyl::renderer::Renderer> renderer;
    std::unique_ptr<cyveyl::scene::TextureManager> tex_mgr;
    // Textures of the cached scene only: emptied at every rebuild.
    std::unique_ptr<cyveyl::scene::TextureManager> scene_tex;

    // One-time procedural PBR texture library (albedo + tangent normal, bindless with mips!)
    PbrTexPair tex_asphalt, tex_road, tex_sidewalk, tex_masonry, tex_glass, tex_roof, tex_concrete, tex_foliage;
    uint32_t pbr_tex_count = 0;

    // One-time prefiltered HDR Sky IBL environments for 0=Day, 1=Golden Sunset, 2=Night City!
    std::array<CachedIblMood, 3> ibl_moods;

    // Persistent GpuScene Cache for 60+ FPS camera orbiting in Seedxel Studio!
    std::unique_ptr<cyveyl::scene::GpuScene> cached_scene;
    uint64_t cached_scene_key = 0;
    std::size_t cached_meshlets = 0;
    std::size_t cached_verts = 0;
    std::size_t cached_tris = 0;
    uint32_t cached_pbr_textures = 0;

    // Reusable offscreen RGBA8 target + CPU staging readback buffer (cached by W x H!)
    cyveyl::rhi::TextureHandle target_tex{};
    cyveyl::rhi::BufferHandle readback_buf{};
    uint32_t target_w = 0, target_h = 0;

    bool initialized = false;
    bool failed = false;
    std::string init_error;

    void bind_volk() const {
        if (!device) return;
        const auto vki = cyveyl::interop::vulkanDeviceInfo(*device);
        if (vki.instance != VK_NULL_HANDLE) volkLoadInstance(vki.instance);
        if (vki.device != VK_NULL_HANDLE) volkLoadDevice(vki.device);
    }

    uint32_t add_texture(uint32_t w, uint32_t h, const std::vector<uint8_t>& pixels, bool srgb, const std::string& name) {
        auto res = tex_mgr->createTextureRgba8(w, h, pixels, srgb, /*mips=*/true, /*streamable=*/false, name);
        if (!res.isOk()) return cyveyl::kInvalidBindlessIndex;
        ++pbr_tex_count;
        return tex_mgr->bindlessIndex(res.value());
    }

    void create_pbr_pair(const std::string& kind, PbrTexPair& out) {
        std::vector<uint8_t> alb, nrm;
        synth_pbr_tile(kind, 256u, alb, nrm);
        out.albedo_idx = add_texture(256u, 256u, alb, true, kind + "_albedo");
        out.normal_idx = add_texture(256u, 256u, nrm, false, kind + "_normal");
    }

    void create_facade(bool glass, PbrTexPair& out) {
        const FacadePixels px = synth_facade(glass);
        const uint32_t w = kFacadeBays * kFacadeCell, h = kFacadeFloors * kFacadeCell;
        const std::string name = glass ? "glass_tower" : "masonry";
        out.albedo_idx = add_texture(w, h, px.albedo, true, name + "_albedo");
        out.normal_idx = add_texture(w, h, px.normal, false, name + "_normal");
        out.orm_idx = add_texture(w, h, px.orm, false, name + "_orm");
        for (std::size_t mood = 0; mood < 3; ++mood) {
            out.emissive_idx[mood] = add_texture(w, h, px.emissive[mood], true, name + "_lit" + std::to_string(mood));
        }
    }

    void create_road(PbrTexPair& out) {
        std::vector<uint8_t> alb, nrm, orm;
        synth_road(512u, alb, nrm, orm);
        out.albedo_idx = add_texture(512u, 512u, alb, true, "road_albedo");
        out.normal_idx = add_texture(512u, 512u, nrm, false, "road_normal");
        out.orm_idx = add_texture(512u, 512u, orm, false, "road_orm");
    }

    void build_ibl_moods() {
        cyveyl::scene::GpuScene tmp_scene(*device);
        const uint32_t samp = tex_mgr->defaultPbrSamplerIndex();
        struct MoodCfg {
            std::array<float, 3> sun_dir;
            std::array<float, 3> sun_col;
            std::array<float, 3> sky_col;
            std::array<float, 3> gnd_col;
            float intensity;
        };
        const std::array<MoodCfg, 3> cfgs = {{
            // 0: Vivid Azure Daylight (soft blue atmospheric horizon haze below horizon for drone/aerial views!)
            {{0.54f, 0.40f, 0.74f}, {16.0f, 14.2f, 11.2f}, {0.30f, 0.68f, 1.78f}, {0.36f, 0.52f, 0.78f}, 0.45f},
            // 1: Golden Hour Sunset (dramatic warm amber/coral sky & glowing atmospheric horizon!)
            {{0.72f, 0.65f, 0.24f}, {24.0f, 10.5f, 3.2f}, {1.65f, 0.72f, 0.34f}, {0.62f, 0.36f, 0.26f}, 1.22f},
            // 2: Deep Twilight Night City (moonlit navy horizon letting neon/windows pop)
            {{-0.35f, 0.70f, 0.62f}, {1.8f, 2.4f, 4.4f}, {0.035f, 0.075f, 0.22f}, {0.025f, 0.045f, 0.11f}, 0.65f},
        }};
        for (std::size_t m = 0; m < 3; ++m) {
            auto env_res = tex_mgr->createProceduralHdrEnvironment(
                256u, 128u, cfgs[m].sun_dir, cfgs[m].sun_col, cfgs[m].sky_col, cfgs[m].gnd_col);
            if (!env_res.isOk()) continue;
            ibl_moods[m].env_h = env_res.value();
            const uint32_t env_idx = tex_mgr->bindlessIndex(ibl_moods[m].env_h);
            auto ibl_res = renderer->buildAndBindIblEnvironment(tmp_scene, env_idx, samp, cfgs[m].intensity, 0.0f);
            if (ibl_res.isOk() && ibl_res.value().valid()) {
                ibl_moods[m].ibl = std::move(ibl_res).takeValue();
                ibl_moods[m].valid = true;
            }
        }
        tmp_scene.clear();
    }

    bool ensure_initialized() {
        if (initialized) return true;
        if (failed) return false;

        cyveyl::rhi::DeviceDesc dev_desc{};
        dev_desc.applicationName = "SeedxelCyveylViewport";
        dev_desc.enableValidation = false;
        dev_desc.headless = true;

        auto dev_res = cyveyl::rhi::createVulkanDevice(dev_desc);
        if (!dev_res.isOk()) {
            failed = true;
            init_error = "Cyveyl Vulkan device creation failed";
            return false;
        }
        device = std::move(dev_res).takeValue();

        shader_sys = std::make_unique<cyveyl::shader::ShaderSystem>(device.get());
        const std::filesystem::path cyv_shaders(runtime_file("cyveyl/shaders", SEEDXEL_CYVEYL_SHADERS_DIR));
        const std::filesystem::path cyv_spv(runtime_file("cyveyl/spv", SEEDXEL_CYVEYL_SPIRV_DIR));
        shader_sys->addDefaultIncludeDir(cyv_shaders);
        shader_sys->addDefaultIncludeDir(std::filesystem::path(runtime_file("cyprisme/shaders", SEEDXEL_CYPRISME_SHADERS_DIR)));
        shader_sys->addDefaultIncludeDir(std::filesystem::path(runtime_file("cyprisme/shared", SEEDXEL_CYPRISME_SHARED_HEADERS_DIR)));

        renderer = std::make_unique<cyveyl::renderer::Renderer>();
        cyveyl::renderer::RendererDesc rdesc{};
        rdesc.shaderSourceRoot = cyv_shaders;
        rdesc.precompiledSpvDir = cyv_spv;
        rdesc.shadowMapResolution = 2048u;

        const auto init_st = renderer->initialize(*device, *shader_sys, rdesc);
        if (!init_st.isOk()) {
            renderer.reset();
            shader_sys.reset();
            device.reset();
            failed = true;
            init_error = "Cyveyl Renderer::initialize failed (check SPIR-V dir: " + path_to_utf8(cyv_spv) + ")";
            return false;
        }

        tex_mgr = std::make_unique<cyveyl::scene::TextureManager>(*device);
        if (tex_mgr->initialize().isOk()) {
            create_pbr_pair("asphalt", tex_asphalt);
            create_pbr_pair("sidewalk", tex_sidewalk);
            create_road(tex_road);
            create_facade(false, tex_masonry);
            create_facade(true, tex_glass);
            create_pbr_pair("roof", tex_roof);
            create_pbr_pair("concrete_fracture", tex_concrete);
            create_pbr_pair("foliage", tex_foliage);
            build_ibl_moods();
        }
        scene_tex = std::make_unique<cyveyl::scene::TextureManager>(*device);
        cached_scene = std::make_unique<cyveyl::scene::GpuScene>(*device);

        initialized = true;
        static const bool registered = std::atexit([]() { shutdown_cyveyl_runtime(); }) == 0;
        (void)registered;
        return true;
    }

    bool ensure_render_target(uint32_t w, uint32_t h) {
        if (target_tex.valid() && readback_buf.valid() && target_w == w && target_h == h) return true;
        (void)device->waitIdle();
        if (readback_buf.valid()) { device->destroyBuffer(readback_buf); readback_buf = {}; }
        if (target_tex.valid()) { device->destroyTexture(target_tex); target_tex = {}; }

        cyveyl::rhi::TextureDesc td{};
        td.extent = {w, h, 1u};
        td.format = cyveyl::rhi::Format::RGBA8_UNORM;
        td.usage = cyveyl::rhi::TextureUsage::Storage | cyveyl::rhi::TextureUsage::ColorAttachment |
                   cyveyl::rhi::TextureUsage::TransferSrc;
        auto tres = device->createTexture(td);
        if (!tres.isOk()) return false;
        target_tex = tres.value();

        cyveyl::rhi::BufferDesc rbd{};
        rbd.size = static_cast<uint64_t>(w) * h * 4ull;
        rbd.usage = cyveyl::rhi::BufferUsage::TransferDst;
        rbd.memory = cyveyl::rhi::MemoryUsage::GpuToCpu;
        rbd.registerBindless = false;
        auto bres = device->createBuffer(rbd);
        if (!bres.isOk()) {
            device->destroyTexture(target_tex); target_tex = {};
            return false;
        }
        readback_buf = bres.value();
        target_w = w; target_h = h;
        return true;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lock(mtx);
        release();
    }

    // Destroys everything; the next render starts again with a new device. Needs the lock on `mtx`.
    void release() {
        if (!device) return; // the Vulkan loader itself may be missing
        const VolkScope volk;
        bind_volk();
        if (device) (void)device->waitIdle();
        if (cached_scene) {
            cached_scene->clear();
            cached_scene.reset();
        }
        if (readback_buf.valid() && device) { device->destroyBuffer(readback_buf); readback_buf = {}; }
        if (target_tex.valid() && device) { device->destroyTexture(target_tex); target_tex = {}; }
        if (renderer) {
            for (auto& m : ibl_moods) {
                if (m.valid) {
                    renderer->destroyIblEnvironment(m.ibl);
                    m.valid = false;
                }
            }
            renderer->shutdown();
            renderer.reset();
        }
        for (auto* textures : {&scene_tex, &tex_mgr}) {
            if (*textures) (*textures)->shutdown();
            textures->reset();
        }
        if (shader_sys) {
            shader_sys->clear();
            shader_sys.reset();
        }
        if (device) {
            (void)device->waitIdle();
            device.reset();
        }
        target_w = target_h = 0;
        pbr_tex_count = 0;
        cached_scene_key = 0;
        initialized = false;
        failed = false;
    }
};

CyveylRuntime& get_runtime() {
    static CyveylRuntime rt;
    return rt;
}

const char* cyveyl_mode_str(cyveyl::renderer::RenderMode m) {
    switch (m) {
    case cyveyl::renderer::RenderMode::RasterPure:        return "RasterPure";
    case cyveyl::renderer::RenderMode::RasterForward:     return "RasterForward";
    case cyveyl::renderer::RenderMode::Hybrid:            return "Hybrid";
    case cyveyl::renderer::RenderMode::PathTraceRealtime: return "PathTraceRealtime";
    case cyveyl::renderer::RenderMode::PathTraceOffline:  return "PathTraceOffline";
    }
    return "RasterPure";
}

// Everything the uploaded scene depends on: the full content of the mesh, and the mood baked into its materials.
uint64_t scene_key_of(const SceneMesh& scene, const Render3DOptions& opts, bool rt_metadata) {
    Hasher h;
    h.update_u64(scene.content_hash);
    h.update_u64(std::min(opts.time_of_day, 2u));
    h.update_f64(opts.rain_wetness);
    h.update_f64(opts.wind_strength);
    h.update_u64((opts.enable_shadows ? 1u : 0u) | (rt_metadata ? 2u : 0u));
    const uint64_t key = h.finalize().lo;
    return key == 0 ? 1u : key;
}

cyveyl::scene::GpuMaterial make_openpbr_material(const CyveylRuntime& rt,
                                                 int mat_id, float r, float g, float b,
                                                 uint32_t time_of_day, float rain_wetness, float extra = 0.0f) {
    cyveyl::scene::MaterialBuilder mb;
    auto to_lin = [](float c) { return std::pow(std::clamp(c, 0.02f, 0.99f), 2.1f); };
    const float lr = to_lin(r), lg = to_lin(g), lb = to_lin(b);
    mb.baseColor(lr, lg, lb);

    const uint32_t samp = rt.tex_mgr ? rt.tex_mgr->defaultPbrSamplerIndex() : cyveyl::kInvalidBindlessIndex;
    auto bind_pair = [&](const PbrTexPair& tp, float nscale) {
        if (tp.albedo_idx != cyveyl::kInvalidBindlessIndex) mb.albedoTexture(tp.albedo_idx, samp);
        if (tp.normal_idx != cyveyl::kInvalidBindlessIndex) mb.normalTexture(tp.normal_idx, nscale, samp);
        if (tp.orm_idx != cyveyl::kInvalidBindlessIndex) mb.ormTexture(tp.orm_idx, samp);
    };
    const uint32_t mood = std::min(time_of_day, 2u);
    const auto bind_windows = [&](const PbrTexPair& tp) {
        if (tp.emissive_idx[mood] == cyveyl::kInvalidBindlessIndex) return;
        const float glow = kFacadeGlow * (mood == 2u ? 1.3f : 1.0f);
        mb.emission(glow, glow, glow).emissiveTexture(tp.emissive_idx[mood], samp);
    };
    const float lamp_boost = mood == 2u ? 2.4f : (mood == 1u ? 1.5f : 1.0f);

    const float wet = std::clamp(rain_wetness, 0.0f, 1.0f);
    switch (mat_id) {
    case 1: // the road texture holds the final colours, markings included
        mb.baseColor(1.0f, 1.0f, 1.0f).roughness(1.0f - wet * 0.80f).coat(wet * 0.94f, 0.05f);
        bind_pair(rt.tex_road, 0.65f);
        break;
    case 2: // Stone sidewalk / plaza pavers
        mb.roughness(0.72f * (1.0f - wet * 0.65f)).coat(wet * 0.55f, 0.14f);
        bind_pair(rt.tex_sidewalk, 0.75f);
        break;
    case 3: // roughness and metalness come from the facade tile
        mb.roughness(1.0f).metallic(1.0f);
        bind_pair(rt.tex_masonry, 0.70f);
        bind_windows(rt.tex_masonry);
        break;
    case 4:
        mb.roughness(1.0f).metallic(1.0f).coat(0.6f, 0.03f);
        bind_pair(rt.tex_glass, 0.55f);
        bind_windows(rt.tex_glass);
        break;
    case 5: // Roof (slate / terracotta tiles)
        mb.roughness(0.62f).coat(0.16f, 0.22f);
        bind_pair(rt.tex_roof, 0.75f);
        break;
    case 6: { // extra = normalised water depth
        const float k = std::pow(std::clamp(extra, 0.0f, 1.0f), 0.55f);
        mb.baseColor(0.025f - 0.015f * k, 0.22f - 0.165f * k, 0.26f - 0.12f * k).roughness(0.04f).coat(1.0f, 0.025f, 1.33f).ior(1.33f);
        break;
    }
    case 7: // Foliage / seasonal leaves
        mb.roughness(0.78f).subsurface(0.24f, 25.0f, lr, lg * 1.15f, lb * 0.8f);
        bind_pair(rt.tex_foliage, 0.60f);
        break;
    case 8: // Standalone PolyMesh (Fracture ruins, Rebar, Radial Glass, 3D Fluid Plumes)
        if (b > r * 1.25f && b > 0.60f) {
            mb.roughness(0.07f).coat(1.0f, 0.03f, 1.52f).ior(1.52f);
        } else if (r < 0.30f && g < 0.24f && b < 0.20f) {
            mb.metallic(0.84f).roughness(0.40f);
        } else {
            mb.roughness(0.84f).diffuseRoughness(0.55f);
            bind_pair(rt.tex_concrete, 0.80f);
        }
        break;
    case 9:
        mb.baseColor(1.0f, 0.88f, 0.62f).roughness(0.2f).emission(4.5f * lamp_boost, 3.3f * lamp_boost, 1.7f * lamp_boost);
        break;
    case 10:
        mb.roughness(0.70f * (1.0f - wet * 0.86f)).coat(wet * 0.94f, 0.05f);
        bind_pair(rt.tex_asphalt, 0.65f);
        break;
    case 11:
        mb.metallic(0.52f).roughness(0.20f).coat(0.8f, 0.05f);
        break;
    case 12: {
        const float glow = 4.2f * (mood == 2u ? 2.6f : (mood == 1u ? 1.6f : 1.0f));
        mb.roughness(0.25f).emission(lr * glow, lg * glow, lb * glow);
        break;
    }
    case 13: { // extra = light received from the lamp of the room
        const float lamp = extra * (mood == 2u ? 3.4f : (mood == 1u ? 1.4f : 0.3f));
        mb.roughness(0.80f).emission(lr * lamp * 1.18f, lg * lamp * 0.86f, lb * lamp * 0.52f);
        break;
    }
    case 14:
        mb.roughness(0.62f);
        break;
    default:
        mb.roughness(0.74f);
        break;
    }
    return mb.build();
}

struct Bucket;

// The bucket each vertex of the source was first copied to, and its index there. Nearly every vertex belongs to one
// bucket: this flat table saves a hash map lookup per triangle corner.
struct VertexHome {
    const Bucket* bucket = nullptr;
    uint32_t id = 0;
};

// Triangles that share a material, ready to be cooked.
struct Bucket {
    int mat_id = 0;
    double r = 0.0, g = 0.0, b = 0.0, extra = 0.0;
    std::size_t triangles = 0;
    cyprisme::RawMesh mesh;
    std::unordered_map<uint32_t, uint32_t> shared; // Vertices first copied to another bucket

    float mean(double sum) const { return static_cast<float>(sum / static_cast<double>(std::max<std::size_t>(1, triangles))); }

    // Adds a triangle whose winding agrees with the vertex normals once in Cyveyl axes.
    template <typename Uv>
    void add_triangle(const std::vector<Vertex3D>& verts, std::vector<VertexHome>& homes, const uint32_t (&tri)[3], const Uv& uv) {
        uint32_t id[3];
        for (int k = 0; k < 3; ++k) {
            const auto next = static_cast<uint32_t>(mesh.positions.size());
            VertexHome& home = homes[tri[k]];
            bool inserted = home.bucket == nullptr;
            if (inserted) home = {this, next};
            id[k] = home.id;
            if (home.bucket != this) {
                const auto entry = shared.emplace(tri[k], next);
                id[k] = entry.first->second;
                inserted = entry.second;
            }
            if (inserted) {
                const Vertex3D& v = verts[tri[k]];
                mesh.positions.push_back(to_cy_pos_f32(v.px, v.py, v.pz));
                mesh.normals.push_back(to_cy_dir(v.nx, v.ny, v.nz));
                mesh.uv0.push_back(uv(v));
            }
        }
        const auto &a = mesh.positions[id[0]], &p = mesh.positions[id[1]], &q = mesh.positions[id[2]];
        const float e1[3] = {p.x - a.x, p.y - a.y, p.z - a.z}, e2[3] = {q.x - a.x, q.y - a.y, q.z - a.z};
        float facing = 0.0f;
        for (int k = 0; k < 3; ++k) {
            const auto& n = mesh.normals[id[k]];
            facing += (e1[1] * e2[2] - e1[2] * e2[1]) * n.x + (e1[2] * e2[0] - e1[0] * e2[2]) * n.y +
                      (e1[0] * e2[1] - e1[1] * e2[0]) * n.z;
        }
        if (facing < 0.0f) std::swap(id[1], id[2]);
        mesh.indices.insert(mesh.indices.end(), {id[0], id[1], id[2]});
        ++triangles;
    }
};

// Rasterizes continuous terrain biome vertex colors onto a 512x512 RGBA8 sRGB Albedo + Normal map!
void build_continuous_terrain_textures(const std::vector<Vertex3D>& verts,
                                       const std::vector<uint32_t>& inds,
                                       float min_x, float max_x, float min_z, float max_z,
                                       uint32_t tex_sz,
                                       std::vector<uint8_t>& out_albedo,
                                       std::vector<uint8_t>& out_normal) {
    const std::size_t N = static_cast<std::size_t>(tex_sz) * tex_sz;
    std::vector<float> r_acc(N, 0.0f), g_acc(N, 0.0f), b_acc(N, 0.0f), w_acc(N, 0.0f), h_acc(N, 0.0f);
    const float inv_x = 1.0f / std::max(1.0f, max_x - min_x);
    const float inv_z = 1.0f / std::max(1.0f, max_z - min_z);

    auto splat_pt = [&](float wx, float wy, float wz, float r, float g, float b) {
        const float u = std::clamp((wx - min_x) * inv_x, 0.0f, 0.999f);
        const float v = std::clamp((wz - min_z) * inv_z, 0.0f, 0.999f);
        const int cx = static_cast<int>(u * static_cast<float>(tex_sz));
        const int cy = static_cast<int>(v * static_cast<float>(tex_sz));
        for (int dy = -1; dy <= 1; ++dy) {
            const int yy = std::clamp(cy + dy, 0, static_cast<int>(tex_sz) - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                const int xx = std::clamp(cx + dx, 0, static_cast<int>(tex_sz) - 1);
                const float wt = (dx == 0 && dy == 0) ? 1.0f : 0.35f;
                const std::size_t id = static_cast<std::size_t>(yy) * tex_sz + static_cast<std::size_t>(xx);
                r_acc[id] += r * wt; g_acc[id] += g * wt; b_acc[id] += b * wt;
                h_acc[id] += wy * wt; w_acc[id] += wt;
            }
        }
    };

    for (std::size_t t = 0; t + 2 < inds.size(); t += 3) {
        const uint32_t i0 = inds[t], i1 = inds[t + 1], i2 = inds[t + 2];
        if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;
        if (static_cast<int>(std::lround(verts[i0].mat_id)) != 0) continue;
        const auto& a = verts[i0]; const auto& b = verts[i1]; const auto& c = verts[i2];
        splat_pt(a.px, a.py, a.pz, a.r, a.g, a.b);
        splat_pt(b.px, b.py, b.pz, b.r, b.g, b.b);
        splat_pt(c.px, c.py, c.pz, c.r, c.g, c.b);
        splat_pt((a.px + b.px + c.px) / 3.0f, (a.py + b.py + c.py) / 3.0f, (a.pz + b.pz + c.pz) / 3.0f,
                 (a.r + b.r + c.r) / 3.0f, (a.g + b.g + c.g) / 3.0f, (a.b + b.b + c.b) / 3.0f);
    }

    // Fill any sparse texels from nearest neighbors (2 quick box-blur fill passes)
    for (int pass = 0; pass < 3; ++pass) {
        for (uint32_t y = 0; y < tex_sz; ++y) {
            for (uint32_t x = 0; x < tex_sz; ++x) {
                const std::size_t id = static_cast<std::size_t>(y) * tex_sz + x;
                if (w_acc[id] > 0.0f) continue;
                float rs = 0, gs = 0, bs = 0, hs = 0, ws = 0;
                const int offs[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
                for (const auto& o : offs) {
                    const int nx = static_cast<int>(x) + o[0], ny = static_cast<int>(y) + o[1];
                    if (nx < 0 || ny < 0 || nx >= static_cast<int>(tex_sz) || ny >= static_cast<int>(tex_sz)) continue;
                    const std::size_t nid = static_cast<std::size_t>(ny) * tex_sz + static_cast<std::size_t>(nx);
                    if (w_acc[nid] > 0.0f) {
                        const float iw = 1.0f / w_acc[nid];
                        rs += r_acc[nid] * iw; gs += g_acc[nid] * iw; bs += b_acc[nid] * iw;
                        hs += h_acc[nid] * iw; ws += 1.0f;
                    }
                }
                if (ws > 0.0f) {
                    r_acc[id] = rs; g_acc[id] = gs; b_acc[id] = bs; h_acc[id] = hs; w_acc[id] = ws;
                }
            }
        }
    }

    out_albedo.resize(N * 4u);
    out_normal.resize(N * 4u);
    std::vector<float> micro_h(N, 0.5f);
    parallel_for(0, tex_sz, 32, [&](std::size_t first, std::size_t last) {
        for (std::size_t y = first; y < last; ++y) {
            const float v = static_cast<float>(y) / static_cast<float>(tex_sz);
            for (uint32_t x = 0; x < tex_sz; ++x) {
                const float u = static_cast<float>(x) / static_cast<float>(tex_sz);
                const std::size_t id = static_cast<std::size_t>(y) * tex_sz + x;
                const float iw = (w_acc[id] > 0.0f) ? (1.0f / w_acc[id]) : 0.0f;
                float r = (iw > 0.0f) ? (r_acc[id] * iw) : 0.28f;
                float g = (iw > 0.0f) ? (g_acc[id] * iw) : 0.42f;
                float b = (iw > 0.0f) ? (b_acc[id] * iw) : 0.22f;
                // Subtle organic micro-detail grain so the 1 km terrain has crisp visual bite up close!
                const float detail = 0.88f + 0.24f * tile_fbm(u, v, 32, 777u);
                r = std::clamp(r * detail, 0.0f, 1.0f);
                g = std::clamp(g * detail, 0.0f, 1.0f);
                b = std::clamp(b * detail, 0.0f, 1.0f);
                const std::size_t o = id * 4u;
                out_albedo[o + 0] = to_u8(r);
                out_albedo[o + 1] = to_u8(g);
                out_albedo[o + 2] = to_u8(b);
                out_albedo[o + 3] = 255u;
                micro_h[id] = detail;
            }
        }
    });
    for (uint32_t y = 0; y < tex_sz; ++y) {
        const uint32_t ym = (y > 0) ? (y - 1u) : 0u, yp = std::min(tex_sz - 1u, y + 1u);
        for (uint32_t x = 0; x < tex_sz; ++x) {
            const uint32_t xm = (x > 0) ? (x - 1u) : 0u, xp = std::min(tex_sz - 1u, x + 1u);
            const float dx = (micro_h[static_cast<std::size_t>(y) * tex_sz + xp] - micro_h[static_cast<std::size_t>(y) * tex_sz + xm]) * 2.2f;
            const float dy = (micro_h[static_cast<std::size_t>(yp) * tex_sz + x] - micro_h[static_cast<std::size_t>(ym) * tex_sz + x]) * 2.2f;
            const float il = 1.0f / std::sqrt(dx * dx + dy * dy + 1.0f);
            const std::size_t o = (static_cast<std::size_t>(y) * tex_sz + x) * 4u;
            out_normal[o + 0] = to_u8((-dx * il) * 0.5f + 0.5f);
            out_normal[o + 1] = to_u8((-dy * il) * 0.5f + 0.5f);
            out_normal[o + 2] = to_u8((il) * 0.5f + 0.5f);
            out_normal[o + 3] = 255u;
        }
    }
}

// CPU side of a scene, cooked without touching Vulkan so that it can run while a user interface keeps drawing.
struct CookedMesh {
    std::string name;
    cyprisme::CyprismeAsset asset;
    int mat_id = 0;
    float r = 1.0f, g = 1.0f, b = 1.0f, extra = 0.0f;
    std::size_t vertices = 0, triangles = 0;
    bool woody = false; // bark keeps its own colour whatever the tint of the plant
    bool ok = false;
};

struct CookedPrototype {
    uint32_t index = 0; // into SceneMesh::prototypes
    std::vector<CookedMesh> parts;
};

struct CookedScene {
    std::vector<CookedMesh> statics;
    std::vector<CookedPrototype> prototypes;
    bool has_terrain = false; // statics[0], with the two textures below
    std::vector<uint8_t> terrain_albedo, terrain_normal;
};

constexpr uint32_t kTerrainTexture = 512;

CookedMesh cook_bucket(Bucket& bucket, std::string name, const cyprisme::CookSettings& settings) {
    CookedMesh out;
    out.name = std::move(name);
    out.mat_id = bucket.mat_id;
    out.r = bucket.mean(bucket.r);
    out.g = bucket.mean(bucket.g);
    out.b = bucket.mean(bucket.b);
    out.extra = bucket.mean(bucket.extra);
    out.vertices = bucket.mesh.positions.size();
    out.triangles = bucket.mesh.indices.size() / 3u;
    if (out.triangles == 0) return out;
    bucket.mesh.materials.push_back({out.name, cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
    bucket.mesh.submeshes.push_back({0u, 0u, static_cast<uint32_t>(bucket.mesh.indices.size())});
    auto cooked = cyprisme::cookMesh(bucket.mesh, settings);
    if (!cooked.isOk()) return out;
    out.asset = std::move(cooked).takeValue().asset;
    out.ok = out.asset.totalResidentMeshlets() > 0u;
    return out;
}

cyskalyr::Vec2 material_uv(int mat_id, const Vertex3D& v) {
    switch (mat_id) {
    case 1: return {v.u, v.v / kDashPeriod};
    case 3: return {v.u / (kMasonryBay * kFacadeBays), v.v / (kFloorHeight * kFacadeFloors)};
    case 4: return {v.u / (kGlassBay * kFacadeBays), v.v / (kFloorHeight * kFacadeFloors)};
    case 2:
    case 10: return {v.u * 0.14f, v.v * 0.14f};
    case 5: return {v.u * 0.10f, v.v * 0.10f};
    default: return {v.u * 0.25f, v.v * 0.25f};
    }
}

// Runs the loops of the mesh cooker on the shared threads, instead of starting new ones for every mesh. Those of a
// mesh cooked inside a parallel_for stay on its thread. The cooked bytes do not depend on it.
class CookJobs final : public cyprisme::ICookJobs {
public:
    uint32_t laneCount() const noexcept override { return static_cast<uint32_t>(parallel_thread_count()); }
    void run(uint32_t slots, const std::function<void(uint32_t)>& body) override {
        parallel_for(0, slots, 1, [&](std::size_t first, std::size_t last) {
            for (std::size_t slot = first; slot < last; ++slot) body(static_cast<uint32_t>(slot));
        });
    }
};

CookedScene cook_scene(const SceneMesh& scene, bool rt_metadata) {
    CookJobs jobs;
    cyprisme::CookSettings settings{};
    settings.buildRtMetadata = rt_metadata;
    settings.jobs = &jobs;

    CookedScene out;
    const auto material_of = [](const Vertex3D& v) { return std::clamp(static_cast<int>(std::lround(v.mat_id)), 0, 15); };
    float min_x = 1e9f, max_x = -1e9f, min_z = 1e9f, max_z = -1e9f;
    for (const auto& v : scene.verts) {
        if (material_of(v) != 0) continue;
        min_x = std::min(min_x, v.px); max_x = std::max(max_x, v.px);
        min_z = std::min(min_z, v.pz); max_z = std::max(max_z, v.pz);
    }
    const float inv_x = 1.0f / std::max(1.0f, max_x - min_x), inv_z = 1.0f / std::max(1.0f, max_z - min_z);

    Bucket terrain;
    std::vector<VertexHome> homes(scene.verts.size());
    std::map<uint32_t, Bucket> buckets; // ordered: the materials keep the same indices from one run to the next
    for (std::size_t t = 0; t + 2 < scene.inds.size(); t += 3) {
        const uint32_t tri[3] = {scene.inds[t], scene.inds[t + 1], scene.inds[t + 2]};
        const auto &v0 = scene.verts[tri[0]], &v1 = scene.verts[tri[1]], &v2 = scene.verts[tri[2]];
        const int mat = material_of(v0);
        if (mat == 0) {
            terrain.add_triangle(scene.verts, homes, tri, [&](const Vertex3D& v) {
                return cyskalyr::Vec2{std::clamp((v.px - min_x) * inv_x, 0.0f, 1.0f), std::clamp((v.pz - min_z) * inv_z, 0.0f, 1.0f)};
            });
            continue;
        }
        const float r = (v0.r + v1.r + v2.r) / 3.0f, g = (v0.g + v1.g + v2.g) / 3.0f, b = (v0.b + v1.b + v2.b) / 3.0f;
        const float extra = (mat == 6 || mat == 13) ? std::clamp((v0.u + v1.u + v2.u) / 3.0f, 0.0f, 1.0f) : 0.0f;
        const auto level = [](float c, float count) { return static_cast<uint32_t>(std::clamp(c, 0.0f, 0.999f) * count); };
        // Materials whose colour comes from a texture or a constant need no colour levels.
        const bool coloured = mat != 1 && mat != 6 && mat != 9;
        uint32_t key = static_cast<uint32_t>(mat) << 16u;
        if (coloured) key |= (level(r, 6.0f) << 9u) | (level(g, 6.0f) << 6u) | (level(b, 6.0f) << 3u);
        key |= level(extra, 6.0f);
        Bucket& bucket = buckets[key];
        bucket.mat_id = mat;
        bucket.r += r; bucket.g += g; bucket.b += b; bucket.extra += extra;
        bucket.add_triangle(scene.verts, homes, tri, [mat](const Vertex3D& v) { return material_uv(mat, v); });
    }

    if (terrain.triangles > 0) {
        build_continuous_terrain_textures(scene.verts, scene.inds, min_x, max_x, min_z, max_z, kTerrainTexture,
                                          out.terrain_albedo, out.terrain_normal);
        out.statics.push_back(cook_bucket(terrain, "SeedxelTerrainLand", settings));
        out.has_terrain = out.statics.back().ok;
        if (!out.has_terrain) out.statics.pop_back();
    }
    // A large mesh keeps every thread busy on its own; the others are cooked side by side.
    constexpr std::size_t kLargeMesh = 50000;
    std::vector<Bucket*> pending;
    for (auto& [key, bucket] : buckets) pending.push_back(&bucket);
    std::vector<CookedMesh> meshes(pending.size());
    const auto cook = [&](std::size_t i) {
        meshes[i] = cook_bucket(*pending[i], "SeedxelBucket_" + std::to_string(i), settings);
        *pending[i] = {};
    };
    std::vector<std::size_t> small;
    for (std::size_t i = 0; i < pending.size(); ++i) {
        if (pending[i]->triangles < kLargeMesh) small.push_back(i);
        else cook(i);
    }
    parallel_for(0, small.size(), 1, [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) cook(small[i]);
    });
    for (auto& mesh : meshes) {
        if (mesh.ok) out.statics.push_back(std::move(mesh));
    }

    std::vector<CookedPrototype> prototypes(scene.prototypes.size());
    const auto cook_prototype = [&](std::size_t p) {
        const auto& proto = scene.prototypes[p];
        if (proto.instance_count == 0) return;
        // Cyveyl shows a limited number of instanced parts, so plants are split in wood and leaves, nothing more.
        Bucket parts[2];
        const auto& range = proto.lods.front();
        std::vector<VertexHome> proto_homes(proto.verts.size());
        for (uint32_t t = 0; t + 2 < range.index_count; t += 3) {
            const uint32_t* at = proto.inds.data() + range.first_index + t;
            const uint32_t tri[3] = {at[0], at[1], at[2]};
            const auto& v = proto.verts[tri[0]];
            const int mat = material_of(v);
            Bucket& bucket = parts[mat == 7 && v.r > v.g * 1.15f ? 0 : 1];
            bucket.mat_id = mat;
            bucket.r += v.r; bucket.g += v.g; bucket.b += v.b;
            bucket.add_triangle(proto.verts, proto_homes, tri, [mat](const Vertex3D& q) { return material_uv(mat, q); });
        }
        CookedPrototype& cooked = prototypes[p];
        cooked.index = static_cast<uint32_t>(p);
        for (int k = 0; k < 2; ++k) {
            CookedMesh mesh = cook_bucket(parts[k], proto.name + (k == 0 ? "_wood" : "_body"), settings);
            mesh.woody = k == 0;
            if (mesh.ok) cooked.parts.push_back(std::move(mesh));
        }
    };
    parallel_for(0, prototypes.size(), 1, [&](std::size_t first, std::size_t last) {
        for (std::size_t p = first; p < last; ++p) cook_prototype(p);
    });
    for (auto& cooked : prototypes) {
        if (!cooked.parts.empty()) out.prototypes.push_back(std::move(cooked));
    }
    return out;
}

// Replaces the cached GPU scene. Needs the Vulkan dispatch of Cyveyl.
void upload_scene(CyveylRuntime& rt, const SceneMesh& source, const CookedScene& cooked, const Render3DOptions& opts) {
    auto& scene = *rt.cached_scene;
    (void)rt.device->waitIdle();
    scene.clear();
    rt.cached_scene_key = 0;
    rt.cached_meshlets = rt.cached_verts = rt.cached_tris = 0;
    rt.cached_pbr_textures = rt.pbr_tex_count;

    const auto upload = [&](const CookedMesh& mesh) {
        auto handle = scene.uploadAsset(mesh.asset, mesh.name);
        if (handle.isOk()) {
            rt.cached_meshlets += static_cast<std::size_t>(mesh.asset.totalResidentMeshlets());
            rt.cached_verts += mesh.vertices;
        }
        return handle;
    };

    for (std::size_t i = 0; i < cooked.statics.size(); ++i) {
        const CookedMesh& mesh = cooked.statics[i];
        cyveyl::scene::GpuMaterial material{};
        if (i == 0 && cooked.has_terrain) {
            const float wet = std::clamp(opts.rain_wetness, 0.0f, 1.0f);
            cyveyl::scene::MaterialBuilder mb;
            mb.baseColor(1.0f, 1.0f, 1.0f).roughness(std::max(0.28f, 0.88f - wet * 0.42f)).diffuseRoughness(0.60f);
            if (wet > 0.1f) mb.coat(wet * 0.45f, 0.16f);
            if (rt.scene_tex->initialize().isOk()) { // drops the textures of the previous scene
                const uint32_t samp = rt.tex_mgr->defaultPbrSamplerIndex();
                auto albedo = rt.scene_tex->createTextureRgba8(kTerrainTexture, kTerrainTexture, cooked.terrain_albedo, true, true, false, "TerrainBiomeAlbedo");
                auto normal = rt.scene_tex->createTextureRgba8(kTerrainTexture, kTerrainTexture, cooked.terrain_normal, false, true, false, "TerrainBiomeNormal");
                if (albedo.isOk()) {
                    mb.albedoTexture(rt.scene_tex->bindlessIndex(albedo.value()), samp);
                    ++rt.cached_pbr_textures;
                }
                if (normal.isOk()) {
                    mb.normalTexture(rt.scene_tex->bindlessIndex(normal.value()), 0.70f, samp);
                    ++rt.cached_pbr_textures;
                }
            }
            material = mb.build();
        } else {
            material = make_openpbr_material(rt, mesh.mat_id, mesh.r, mesh.g, mesh.b, opts.time_of_day, opts.rain_wetness, mesh.extra);
        }
        auto handle = upload(mesh);
        if (!handle.isOk()) continue;
        rt.cached_tris += mesh.triangles;
        (void)scene.addInstance({handle.value(), {0.0, 0.0, 0.0}, cyskalyr::Quat::identity(), {1, 1, 1}, scene.addMaterial(material)});
    }

    std::map<uint32_t, uint32_t> tinted; // material per part and quantised tint
    uint32_t part_id = 0;
    for (const auto& proto : cooked.prototypes) {
        const auto& range = source.prototypes[proto.index];
        // Compact instances carry a yaw, one tilt and a uniform scale. Stretched or leaning ones become ordinary
        // instances as long as their number stays reasonable.
        constexpr std::size_t kMaxExact = 4096;
        std::vector<const InstanceData*> exact;
        std::vector<uint8_t> is_exact(range.instance_count, 0u);
        for (uint32_t i = 0; i < range.instance_count && exact.size() < kMaxExact; ++i) {
            const InstanceData& d = source.instances[range.first_instance + i];
            const float lo = std::min({d.sx, d.sy, d.sz}), hi = std::max({d.sx, d.sy, d.sz});
            if (hi - lo > 0.05f * hi || std::abs(d.tilt_x) > 0.03f || std::abs(d.tilt_z) > 0.03f) {
                is_exact[i] = 1u;
                exact.push_back(&d);
            }
        }
        for (const auto& part : proto.parts) {
            auto handle = upload(part);
            if (!handle.isOk()) continue;
            rt.cached_tris += part.triangles * range.instance_count;
            const auto material_for = [&](const InstanceData& d) {
                const bool keep = part.woody && std::max({d.r, d.g, d.b}) < 0.8f; // tint meant for the leaves
                const float tint[3] = {keep ? 1.0f : d.r, keep ? 1.0f : d.g, keep ? 1.0f : d.b};
                uint32_t key = part_id << 15u;
                float rgb[3] = {part.r, part.g, part.b};
                for (int k = 0; k < 3; ++k) {
                    const auto level = static_cast<uint32_t>(std::clamp(tint[k] * 10.0f + 0.5f, 0.0f, 31.0f));
                    key |= level << (5 * k);
                    rgb[k] *= static_cast<float>(level) * 0.1f;
                }
                const auto [it, inserted] = tinted.emplace(key, 0u);
                if (inserted) {
                    it->second = scene.addMaterial(make_openpbr_material(rt, part.mat_id, rgb[0], rgb[1], rgb[2], opts.time_of_day, opts.rain_wetness));
                }
                return it->second;
            };
            for (const InstanceData* d : exact) {
                (void)scene.addInstance({handle.value(), to_cy_pos_f64({d->px, d->py, d->pz}), to_cy_rotation(*d),
                                         {d->sx, d->sz, d->sy}, material_for(*d)});
            }
            std::vector<cyveyl::scene::CompactInstanceData> compact;
            compact.reserve(range.instance_count - exact.size());
            for (uint32_t i = 0; i < range.instance_count; ++i) {
                if (is_exact[i]) continue;
                const InstanceData& d = source.instances[range.first_instance + i];
                cyveyl::scene::CompactInstanceData c{};
                c.posOffset = to_cy_pos_f32(d.px, d.py, d.pz);
                c.scale = std::cbrt(std::abs(d.sx * d.sy * d.sz));
                c.yawRad = d.yaw;
                c.pitchRad = 0.0f;
                c.materialOverride = material_for(d);
                c.seed = i * 2654435761u;
                compact.push_back(c);
            }
            if (!compact.empty()) {
                cyveyl::scene::MassiveInstanceBatchDesc desc{};
                desc.mesh = handle.value();
                desc.materialIndex = compact.front().materialOverride;
                desc.maxDrawDistance = 500000.0f;
                desc.lod1Distance = 120000.0f;
                desc.windStrength = part.woody ? 0.0f : std::clamp(opts.wind_strength, 0.0f, 4.0f) * 2.0f;
                desc.windFrequency = 1.6f;
                desc.debugName = part.name;
                (void)scene.addMassiveInstanceBatch(desc, compact);
            }
            ++part_id;
        }
    }

    // 3. Directional Sun + Pre-filtered HDR Sky IBL Environment (vivid Day / Golden Sunset / Night City!)
    cyveyl::scene::LightDesc sun{};
    sun.type = cyveyl::scene::LightType::Directional;
    sun.castShadows = opts.enable_shadows;
    if (opts.time_of_day == 1u) {
        sun.direction = to_cy_dir(0.72f, 0.24f, 0.65f);
        sun.color = {1.0f, 0.58f, 0.26f};
        sun.intensity = 4.6f;
        sun.angularRadius = 0.055f;
    } else if (opts.time_of_day >= 2u) {
        sun.direction = to_cy_dir(-0.35f, 0.62f, 0.70f);
        sun.color = {0.42f, 0.58f, 0.95f};
        sun.intensity = 0.55f;
        sun.angularRadius = 0.04f;
    } else {
        sun.direction = to_cy_dir(0.54f, 0.74f, 0.40f);
        sun.color = {1.0f, 0.96f, 0.89f};
        sun.intensity = 4.8f;
        sun.angularRadius = 0.03f;
    }
    scene.addLight(sun);

    const std::size_t mood_idx = std::min<std::size_t>(opts.time_of_day, 2u);
    if (rt.ibl_moods[mood_idx].valid) {
        const auto& ibl = rt.ibl_moods[mood_idx].ibl;
        scene.setIblEnvironment(ibl.envSampledIndex, ibl.irradianceSampledIndex, ibl.specularSampledIndex,
                                ibl.samplerIndex, ibl.intensity,
                                static_cast<float>(std::max(1u, ibl.specularMipCount) - 1u), 0.0f);
    }
}

std::size_t count_visible_instances(const SceneMesh& scene, const Camera3D& cam, float aspect) {
    const Vec3f eye = cam.eye_position();
    const Vec3f fwd = normalize(cam.target - eye);
    const Vec3f right = normalize(Vec3f{fwd.z, 0.0f, -fwd.x});
    const Vec3f up = normalize(Vec3f{right.y * fwd.z - right.z * fwd.y, right.z * fwd.x - right.x * fwd.z,
                                     right.x * fwd.y - right.y * fwd.x});
    const auto dot = [](const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    const float tan_y = std::tan(cam.fov_deg * 3.14159265f / 360.0f), tan_x = tan_y * aspect;
    const float grow_x = std::sqrt(1.0f + tan_x * tan_x), grow_y = std::sqrt(1.0f + tan_y * tan_y);
    std::size_t visible = 0;
    for (const auto& d : scene.instances) {
        const auto& proto = scene.prototypes[d.prototype];
        const float radius = proto.radius * std::max({std::abs(d.sx), std::abs(d.sy), std::abs(d.sz)});
        const Vec3f rel = instance_point(d, proto.center) - eye;
        const float z = dot(rel, fwd);
        if (z + radius < cam.near_plane || z - radius > cam.far_plane) continue;
        if (std::abs(dot(rel, right)) <= z * tan_x + radius * grow_x && std::abs(dot(rel, up)) <= z * tan_y + radius * grow_y) ++visible;
    }
    return visible;
}

std::string describe(const char* what, const cyveyl::Status& status) {
    return std::string("Cyveyl ") + what + " failed: " + cyveyl::statusCodeName(status.code) +
           (status.message.empty() ? "" : " (" + status.message + ")");
}

// Needs the lock on rt.mtx.
Render3DStats render_scene(CyveylRuntime& rt, const SceneMesh& source, const Camera3D& cam, const Render3DOptions& opts,
                           std::vector<uint8_t>& out_rgba8) {
    Render3DStats stats;
    stats.width = opts.width;
    stats.height = opts.height;
    stats.used_camera = cam;
    stats.backend_name = "Cyveyl 2.4.0";
    if (opts.width == 0 || opts.height == 0) {
        stats.error = "Image size " + std::to_string(opts.width) + "x" + std::to_string(opts.height) + " is not supported";
        return stats;
    }

    using cyveyl::renderer::RenderMode;
    RenderMode mode = RenderMode::RasterPure;
    switch (opts.cyveyl_mode) {
    case CyveylMode::RasterPure:        mode = RenderMode::RasterPure; break;
    case CyveylMode::RasterForward:     mode = RenderMode::RasterForward; break;
    case CyveylMode::Hybrid:            mode = RenderMode::Hybrid; break;
    case CyveylMode::PathTraceRealtime: mode = RenderMode::PathTraceRealtime; break;
    case CyveylMode::PathTraceOffline:  mode = RenderMode::PathTraceOffline; break;
    }
    const auto uses_rt = [](RenderMode m) {
        return m == RenderMode::Hybrid || m == RenderMode::PathTraceRealtime || m == RenderMode::PathTraceOffline;
    };

    if (!rt.initialized) {
        const VolkScope volk;
        if (!rt.ensure_initialized()) {
            stats.error = rt.init_error;
            return stats;
        }
    }
    auto& device = *rt.device;
    if (uses_rt(mode) && !device.capabilities().hasRayQuery) mode = RenderMode::RasterPure;

    // The cooked scene is uploaded once and reused while the camera moves.
    const uint64_t scene_key = scene_key_of(source, opts, uses_rt(mode));
    const bool cache_hit = rt.cached_scene_key == scene_key;
    CookedScene cooked;
    if (!cache_hit) cooked = cook_scene(source, uses_rt(mode));

    const VolkScope volk;
    rt.bind_volk();
    const auto t0 = std::chrono::steady_clock::now();
    if (!cache_hit) {
        upload_scene(rt, source, cooked, opts);
        rt.cached_scene_key = scene_key;
    }
    auto& scene = *rt.cached_scene;
    scene.setAnimationTime(opts.wind_time_s);

    // Cyveyl needs at least 64 pixels per side: smaller images are rendered at a multiple of their size and averaged.
    const uint32_t factor = std::max({1u, (63u + opts.width) / opts.width, (63u + opts.height) / opts.height});
    const uint32_t W = opts.width * factor, H = opts.height * factor;
    if (!rt.ensure_render_target(W, H)) {
        stats.error = "Cyveyl failed to create a " + std::to_string(W) + "x" + std::to_string(H) + " target";
        return stats;
    }

    cyveyl::scene::Camera cy_cam;
    cy_cam.setPerspective(cam.fov_deg * (3.14159265358979323846f / 180.0f), W, H, std::max(10.0f, cam.near_plane * kMetersToCm));
    cy_cam.setJitterEnabled(false);
    cy_cam.lookAt(to_cy_pos_f64(cam.eye_position()), to_cy_pos_f64(cam.target), cyskalyr::Vec3{0.0f, 0.0f, 1.0f});

    cyveyl::renderer::RenderTargetDesc rtd{};
    rtd.colorTarget = rt.target_tex;
    rtd.extent = {W, H};
    rtd.format = cyveyl::rhi::Format::RGBA8_UNORM;
    rtd.initialLayout = cyveyl::rhi::TextureLayout::Undefined;
    rtd.finalLayout = cyveyl::rhi::TextureLayout::TransferSrc;

    cyveyl::renderer::RenderSettings rs{};
    rs.mode = mode;
    rs.toneMapper = cyveyl::renderer::ToneMapOperator::AgX;
    rs.enableShadows = opts.enable_shadows;
    rs.enableGtao = true;
    rs.enableTaa = false;
    rs.enableBloom = true;
    rs.bloomIntensity = (opts.time_of_day >= 2u) ? 0.34f : 0.14f;
    rs.enableAutoExposure = false;
    rs.exposureBias = (opts.time_of_day >= 2u) ? 0.55f : (opts.time_of_day == 1u ? -0.2f : -0.6f);
    rs.enableMultiScaleAtmosphere = false; // Use our GPU-prefiltered HDR Skybox & IBL!
    rs.enableVolumetricFog = opts.enable_volumetric_fog;
    rs.enableVolumetricClouds = opts.enable_volumetric_clouds;
    rs.enableDdgi = opts.enable_ddgi && device.capabilities().hasRayQuery;
    rs.framesInFlight = 1u;
    rs.maxBounces = 4u;
    if (opts.mode == 1u) rs.debugView = cyveyl::debug::DebugViewMode::WorldNormal;
    else if (opts.mode == 2u) rs.debugView = cyveyl::debug::DebugViewMode::DepthLinear;

    const uint32_t frames = mode == RenderMode::PathTraceOffline ? std::clamp(opts.pathtrace_spp, 1u, 64u)
                                                                 : (mode == RenderMode::PathTraceRealtime ? 4u : 1u);
    rt.renderer->resetTemporalHistory();
    for (uint32_t i = 0; i < frames; ++i) {
        rs.resetAccumulation = i == 0u;
        if (const auto status = rt.renderer->renderFrame(scene, cy_cam, rtd, rs); !status.isOk()) {
            stats.error = describe("renderFrame", status);
            return stats;
        }
        rtd.initialLayout = cyveyl::rhi::TextureLayout::TransferSrc;
    }

    auto commands = device.beginCommandList(cyveyl::rhi::QueueType::Graphics);
    if (!commands.isOk()) {
        stats.error = "Cyveyl failed to record readback command list";
        return stats;
    }
    auto cmd = std::move(commands).takeValue();
    cyveyl::rhi::BufferTextureCopyRegion region{};
    region.textureExtent = {W, H, 1u};
    cmd->copyTextureToBuffer(rt.target_tex, cyveyl::rhi::TextureLayout::TransferSrc, rt.readback_buf, region);
    if (const auto status = device.submitAndWait(std::move(cmd)); !status.isOk()) {
        stats.error = describe("image readback", status);
        return stats;
    }
    const auto info = device.bufferInfo(rt.readback_buf);
    if (!info.isOk() || info.value().mappedData == nullptr) {
        stats.error = "Cyveyl failed to map readback buffer";
        return stats;
    }
    const auto* pixels = static_cast<const uint8_t*>(info.value().mappedData);
    out_rgba8.resize(static_cast<std::size_t>(opts.width) * opts.height * 4u);
    if (factor == 1u) std::memcpy(out_rgba8.data(), pixels, out_rgba8.size());
    for (uint32_t y = 0; y < opts.height; ++y) {
        for (uint32_t x = 0; x < opts.width; ++x) {
            uint8_t* o = out_rgba8.data() + (static_cast<std::size_t>(y) * opts.width + x) * 4u;
            for (uint32_t k = 0; k < 3u && factor > 1u; ++k) {
                uint32_t sum = 0;
                for (uint32_t j = 0; j < factor; ++j) {
                    for (uint32_t i = 0; i < factor; ++i) {
                        sum += pixels[(static_cast<std::size_t>(y * factor + j) * W + x * factor + i) * 4u + k];
                    }
                }
                o[k] = static_cast<uint8_t>((sum + factor * factor / 2u) / (factor * factor));
            }
            o[3] = 255u;
        }
    }

    stats.ok = true;
    stats.gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stats.vertices = rt.cached_verts;
    stats.triangles = rt.cached_tris;
    stats.instances_submitted = source.instances.size();
    stats.instances_visible = count_visible_instances(source, cam, static_cast<float>(W) / static_cast<float>(H));
    stats.used_shadows = opts.enable_shadows && opts.mode == 0u;
    stats.used_indirect_instancing = !source.instances.empty();
    stats.used_cyveyl = true;
    stats.used_ray_tracing = uses_rt(mode);
    stats.cache_hit = cache_hit;
    stats.bound_pbr_textures = rt.cached_pbr_textures;
    stats.cyprisme_meshlets = rt.cached_meshlets;
    stats.cyveyl_mode_name = cyveyl_mode_str(mode);
    return stats;
}

} // namespace

bool cyveyl_compiled_in() { return true; }

void shutdown_cyveyl_runtime() {
    get_runtime().shutdown();
}

void lose_cyveyl_device_for_testing() {
    auto& rt = get_runtime();
    std::lock_guard<std::mutex> lock(rt.mtx);
    if (rt.device) rt.device->simulateDeviceLostForTesting("Seedxel test");
}

Render3DStats render_scene_cyveyl_rgba8(const SceneMesh& source, const Camera3D& cam, const Render3DOptions& opts,
                                        std::vector<uint8_t>& out_rgba8) {
    auto& rt = get_runtime();
    std::lock_guard<std::mutex> lock(rt.mtx);
    Render3DStats stats = render_scene(rt, source, cam, opts, out_rgba8);
    // A driver reset, whichever program caused it, takes the device and everything on it away for good: only a new
    // device can render again, for this image and for all the following ones.
    if (stats.ok || !rt.device || !rt.device->isDeviceLost()) return stats;
    const std::string first_error = stats.error;
    rt.release();
    stats = render_scene(rt, source, cam, opts, out_rgba8);
    if (stats.ok) return stats;
    stats.error += "; the GPU was lost just before: " + first_error;
    // The driver may still be restarting: let the next image try again.
    if (rt.device && rt.device->isDeviceLost()) rt.release();
    rt.failed = false;
    return stats;
}

#else

bool cyveyl_compiled_in() { return false; }
void shutdown_cyveyl_runtime() {}
void lose_cyveyl_device_for_testing() {}

Render3DStats render_scene_cyveyl_rgba8(const SceneMesh&, const Camera3D& cam, const Render3DOptions& opts,
                                        std::vector<uint8_t>&) {
    Render3DStats s;
    s.width = opts.width;
    s.height = opts.height;
    s.used_camera = cam;
    s.error = "Seedxel was built without Cyveyl (SEEDXEL_HAS_CYVEYL=0)";
    return s;
}

#endif

} // namespace sx::viewport::detail
