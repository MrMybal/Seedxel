#include "viewport_internal.hpp"
#include "sx/core/runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <unordered_map>

#ifdef SEEDXEL_HAS_CYVEYL
#include <volk.h>
#include <cyprisme/cook/Cooker.h>
#include <cyveyl/Cyveyl.h>
#include <cyveyl/interop/VulkanInterop.h>
#include <cyveyl/scene/TextureManager.h>
#endif

namespace sx::viewport::detail {

#ifdef SEEDXEL_HAS_CYVEYL

namespace {

// Determinant +1 coordinate transform: Seedxel (Y-up, meters) -> Cyveyl/CySkalyr (Z-up, centimeters).
// Preserves exact CCW triangle winding and outward normals!
constexpr float kMetersToCm = 100.0f;

inline cyskalyr::Vec3 to_cy_pos_f32(float x, float y, float z) {
    return {x * kMetersToCm, -z * kMetersToCm, y * kMetersToCm};
}
inline cyskalyr::DVec3 to_cy_pos_f64(const Vec3f& p) {
    return {static_cast<double>(p.x) * 100.0, -static_cast<double>(p.z) * 100.0, static_cast<double>(p.y) * 100.0};
}
inline cyskalyr::Vec3 to_cy_dir(float x, float y, float z) {
    const float l = std::sqrt(x * x + y * y + z * z);
    if (l <= 1e-6f) return {0.0f, 0.0f, 1.0f};
    return {x / l, -z / l, y / l};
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
            } else if (kind == "masonry") {
                // Haussmann limestone ashlar + subtle window bay framing
                const int row = static_cast<int>(v * 12.0f);
                const float sx = std::fmod(u * 6.0f + ((row & 1) ? 0.5f : 0.0f), 1.0f);
                const float sy = std::fmod(v * 12.0f, 1.0f);
                const bool mortar = (sx < 0.04f || sy < 0.06f);
                const float block_var = 0.90f + 0.16f * hash2(static_cast<int>(u * 6.0f), row, 193u);
                const float val = mortar ? 0.72f : (block_var * (0.90f + 0.18f * n1));
                r = val; g = val * 0.98f; b = val * 0.95f;
                h = mortar ? 0.22f : (0.75f + 0.15f * n2);
            } else if (kind == "glass_tower") {
                // Curtain-wall aluminum mullions + crisp reflective glass panels
                const float gx = std::fmod(u * 6.0f, 1.0f);
                const float gy = std::fmod(v * 8.0f, 1.0f);
                const bool mullion = (gx < 0.07f || gy < 0.08f);
                const float pane_var = 0.84f + 0.28f * hash2(static_cast<int>(u * 6.0f), static_cast<int>(v * 8.0f), 503u);
                if (mullion) {
                    r = 0.42f; g = 0.46f; b = 0.52f;
                    h = 0.88f;
                } else {
                    r = 0.88f * pane_var; g = 0.94f * pane_var; b = 1.0f * pane_var;
                    h = 0.35f + 0.04f * n1;
                }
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

    const float bump = (kind == "concrete_fracture") ? 4.2f : ((kind == "glass_tower") ? 2.4f : 3.0f);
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

struct PbrTexPair {
    cyveyl::scene::TextureAssetHandle albedo_h{};
    cyveyl::scene::TextureAssetHandle normal_h{};
    uint32_t albedo_idx = cyveyl::kInvalidBindlessIndex;
    uint32_t normal_idx = cyveyl::kInvalidBindlessIndex;
};

struct CachedIblMood {
    cyveyl::scene::TextureAssetHandle env_h{};
    cyveyl::renderer::IblEnvironmentSet ibl{};
    bool valid = false;
};

struct CyveylRuntime {
    std::mutex mtx;
    std::unique_ptr<cyveyl::rhi::Device> device;
    std::unique_ptr<cyveyl::shader::ShaderSystem> shader_sys;
    std::unique_ptr<cyveyl::renderer::Renderer> renderer;
    std::unique_ptr<cyveyl::scene::TextureManager> tex_mgr;

    // One-time procedural PBR texture library (albedo + tangent normal, bindless with mips!)
    PbrTexPair tex_asphalt, tex_sidewalk, tex_masonry, tex_glass, tex_roof, tex_concrete, tex_foliage;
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
    cyveyl::scene::TextureAssetHandle terrain_albedo_h{};
    cyveyl::scene::TextureAssetHandle terrain_normal_h{};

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

    void create_pbr_pair(const std::string& kind, PbrTexPair& out) {
        std::vector<uint8_t> alb, nrm;
        synth_pbr_tile(kind, 256u, alb, nrm);
        auto a_res = tex_mgr->createTextureRgba8(256u, 256u, alb, /*srgb=*/true, /*mips=*/true, /*streamable=*/false, kind + "_albedo");
        auto n_res = tex_mgr->createTextureRgba8(256u, 256u, nrm, /*srgb=*/false, /*mips=*/true, /*streamable=*/false, kind + "_normal");
        if (a_res.isOk()) {
            out.albedo_h = a_res.value();
            out.albedo_idx = tex_mgr->bindlessIndex(out.albedo_h);
            ++pbr_tex_count;
        }
        if (n_res.isOk()) {
            out.normal_h = n_res.value();
            out.normal_idx = tex_mgr->bindlessIndex(out.normal_h);
            ++pbr_tex_count;
        }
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
            {{0.54f, -0.40f, 0.74f}, {16.0f, 14.2f, 11.2f}, {0.30f, 0.68f, 1.78f}, {0.36f, 0.52f, 0.78f}, 1.12f},
            // 1: Golden Hour Sunset (dramatic warm amber/coral sky & glowing atmospheric horizon!)
            {{0.72f, -0.65f, 0.24f}, {24.0f, 10.5f, 3.2f}, {1.65f, 0.72f, 0.34f}, {0.62f, 0.36f, 0.26f}, 1.22f},
            // 2: Deep Twilight Night City (moonlit navy horizon letting neon/windows pop)
            {{-0.35f, -0.70f, 0.62f}, {1.8f, 2.4f, 4.4f}, {0.035f, 0.075f, 0.22f}, {0.025f, 0.045f, 0.11f}, 0.65f},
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
            init_error = "Cyveyl Renderer::initialize failed (check SPIR-V dir: " + cyv_spv.string() + ")";
            return false;
        }

        tex_mgr = std::make_unique<cyveyl::scene::TextureManager>(*device);
        if (tex_mgr->initialize().isOk()) {
            create_pbr_pair("asphalt", tex_asphalt);
            create_pbr_pair("sidewalk", tex_sidewalk);
            create_pbr_pair("masonry", tex_masonry);
            create_pbr_pair("glass_tower", tex_glass);
            create_pbr_pair("roof", tex_roof);
            create_pbr_pair("concrete_fracture", tex_concrete);
            create_pbr_pair("foliage", tex_foliage);
            build_ibl_moods();
        }
        cached_scene = std::make_unique<cyveyl::scene::GpuScene>(*device);

        initialized = true;
        std::atexit([]() { shutdown_cyveyl_runtime(); });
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
        if (tex_mgr) {
            tex_mgr->shutdown();
            tex_mgr.reset();
        }
        if (shader_sys) {
            shader_sys->clear();
            shader_sys.reset();
        }
        if (device) {
            (void)device->waitIdle();
            device.reset();
        }
        cached_scene_key = 0;
        initialized = false;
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

// Fast 64-bit FNV-1a structural fingerprint of scene geometry & lighting mood for 60+ FPS GpuScene caching!
uint64_t compute_scene_fingerprint(const std::vector<Vertex3D>& verts,
                                   const std::vector<uint32_t>& inds,
                                   const std::vector<InstanceData>& gpu_instances,
                                   const Bounds3f& bounds,
                                   uint32_t time_of_day,
                                   float rain_wetness,
                                   bool wants_rt) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    auto mix_f = [&](float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); mix(u); };
    mix(verts.size()); mix(inds.size()); mix(gpu_instances.size());
    mix(time_of_day); mix_f(rain_wetness); mix(wants_rt ? 1ull : 0ull);
    mix_f(bounds.min_pt.x); mix_f(bounds.min_pt.y); mix_f(bounds.min_pt.z);
    mix_f(bounds.max_pt.x); mix_f(bounds.max_pt.y); mix_f(bounds.max_pt.z);

    if (!verts.empty()) {
        const std::size_t step = std::max<std::size_t>(1, verts.size() / 64u);
        for (std::size_t i = 0; i < verts.size(); i += step) {
            mix_f(verts[i].px); mix_f(verts[i].py); mix_f(verts[i].pz);
            mix_f(verts[i].r);  mix_f(verts[i].g);  mix_f(verts[i].b);
            mix_f(verts[i].mat_id);
        }
    }
    if (!gpu_instances.empty()) {
        const std::size_t step = std::max<std::size_t>(1, gpu_instances.size() / 32u);
        for (std::size_t i = 0; i < gpu_instances.size(); i += step) {
            mix_f(gpu_instances[i].px); mix_f(gpu_instances[i].py); mix_f(gpu_instances[i].pz);
        }
    }
    return h == 0 ? 1ull : h;
}

cyveyl::scene::GpuMaterial make_openpbr_material(const CyveylRuntime& rt,
                                                 int mat_id, float r, float g, float b,
                                                 uint32_t time_of_day, float rain_wetness) {
    cyveyl::scene::MaterialBuilder mb;
    auto to_lin = [](float c) { return std::pow(std::clamp(c, 0.02f, 0.99f), 2.1f); };
    const float lr = to_lin(r), lg = to_lin(g), lb = to_lin(b);
    mb.baseColor(lr, lg, lb);

    const uint32_t samp = rt.tex_mgr ? rt.tex_mgr->defaultPbrSamplerIndex() : cyveyl::kInvalidBindlessIndex;
    auto bind_pair = [&](const PbrTexPair& tp, float nscale) {
        if (tp.albedo_idx != cyveyl::kInvalidBindlessIndex) mb.albedoTexture(tp.albedo_idx, samp);
        if (tp.normal_idx != cyveyl::kInvalidBindlessIndex) mb.normalTexture(tp.normal_idx, nscale, samp);
    };

    const float wet = std::clamp(rain_wetness, 0.0f, 1.0f);
    switch (mat_id) {
    case 0: // Specular Water / Flood surface separated from textured land terrain
        mb.roughness(0.045f).coat(1.0f, 0.03f, 1.33f).ior(1.33f);
        break;
    case 1: // Asphalt road + procedural grain & normal
        mb.roughness(0.76f * (1.0f - wet * 0.86f)).coat(wet * 0.94f, 0.05f);
        bind_pair(rt.tex_asphalt, 0.65f);
        break;
    case 2: // Stone sidewalk / plaza pavers
        mb.roughness(0.72f * (1.0f - wet * 0.65f)).coat(wet * 0.55f, 0.14f);
        bind_pair(rt.tex_sidewalk, 0.75f);
        break;
    case 3: // Masonry / Haussmann / concrete facade
        mb.roughness(0.78f).diffuseRoughness(0.45f);
        bind_pair(rt.tex_masonry, 0.70f);
        break;
    case 4: // Glass skyscraper curtain-wall / windows
        mb.metallic(0.24f).roughness(0.08f).coat(1.0f, 0.03f);
        bind_pair(rt.tex_glass, 0.55f);
        if (time_of_day == 2u) {
            mb.emission(lr * 3.0f + 0.40f, lg * 2.5f + 0.30f, lb * 1.8f + 0.16f);
        }
        break;
    case 5: // Roof (slate / terracotta tiles)
        mb.roughness(0.62f).coat(0.16f, 0.22f);
        bind_pair(rt.tex_roof, 0.75f);
        break;
    case 6: // Water OR warm emissive streetlamps
        if (r > 0.82f && g > 0.68f && b < 0.65f) {
            mb.roughness(0.22f).emission(r * 18.0f, g * 14.0f, b * 6.5f);
        } else {
            mb.roughness(0.04f).coat(1.0f, 0.025f, 1.33f).ior(1.33f);
        }
        break;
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
    default:
        mb.roughness(0.74f);
        break;
    }
    return mb.build();
}

struct BucketAccum {
    int mat_id = 0;
    double r_sum = 0.0, g_sum = 0.0, b_sum = 0.0;
    std::size_t tri_count = 0;
    cyprisme::RawMesh mesh;
    std::unordered_map<uint32_t, uint32_t> remap;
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
    for (uint32_t y = 0; y < tex_sz; ++y) {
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

void rebuild_cached_gpu_scene(CyveylRuntime& rt,
                              const std::vector<Vertex3D>& verts,
                              const std::vector<uint32_t>& inds,
                              const std::vector<Vertex3D>& inst_verts,
                              const std::vector<uint32_t>& inst_inds,
                              const std::vector<InstanceData>& gpu_instances,
                              const Render3DOptions& opts,
                              bool wants_rt) {
    auto& device = *rt.device;
    auto& scene = *rt.cached_scene;
    (void)device.waitIdle();
    scene.clear();

    cyprisme::CookSettings cook_cfg{};
    cook_cfg.buildRtMetadata = wants_rt && device.capabilities().hasRayQuery;
    cook_cfg.workerThreadCount = 0;

    std::size_t total_meshlets = 0;
    std::size_t total_verts = 0;
    std::size_t total_tris = 0;
    uint32_t scene_pbr_tex = rt.pbr_tex_count;

    // 1. Separate continuous Land Terrain (mat_id==0, non-water) into ONE textured 512x512 biome CyprismeAsset!
    float t_min_x = 1e9f, t_max_x = -1e9f, t_min_z = 1e9f, t_max_z = -1e9f;
    bool has_terrain = false;
    for (const auto& v : verts) {
        if (static_cast<int>(std::lround(v.mat_id)) == 0) {
            has_terrain = true;
            t_min_x = std::min(t_min_x, v.px); t_max_x = std::max(t_max_x, v.px);
            t_min_z = std::min(t_min_z, v.pz); t_max_z = std::max(t_max_z, v.pz);
        }
    }

    cyprisme::RawMesh terrain_land_mesh;
    std::unordered_map<uint32_t, uint32_t> terrain_remap;
    std::unordered_map<uint32_t, BucketAccum> buckets;
    buckets.reserve(48);

    const float t_inv_x = 1.0f / std::max(1.0f, t_max_x - t_min_x);
    const float t_inv_z = 1.0f / std::max(1.0f, t_max_z - t_min_z);

    if (!verts.empty() && inds.size() >= 3) {
        const std::size_t tc = inds.size() / 3;
        for (std::size_t t = 0; t < tc; ++t) {
            const uint32_t i0 = inds[t * 3 + 0];
            const uint32_t i1 = inds[t * 3 + 1];
            const uint32_t i2 = inds[t * 3 + 2];
            if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;
            const auto& v0 = verts[i0];
            const auto& v1 = verts[i1];
            const auto& v2 = verts[i2];

            const int mid = std::clamp(static_cast<int>(std::lround(v0.mat_id)), 0, 15);
            const float mr = (v0.r + v1.r + v2.r) * (1.0f / 3.0f);
            const float mg = (v0.g + v1.g + v2.g) * (1.0f / 3.0f);
            const float mb = (v0.b + v1.b + v2.b) * (1.0f / 3.0f);

            const bool is_terrain_water = (mid == 0 && mb > mr * 1.28f && mb > 0.24f);
            if (mid == 0 && !is_terrain_water) {
                auto push_tv = [&](uint32_t si) -> uint32_t {
                    auto it = terrain_remap.find(si);
                    if (it != terrain_remap.end()) return it->second;
                    const auto& sv = verts[si];
                    const uint32_t di = static_cast<uint32_t>(terrain_land_mesh.positions.size());
                    terrain_remap.emplace(si, di);
                    terrain_land_mesh.positions.push_back(to_cy_pos_f32(sv.px, sv.py, sv.pz));
                    terrain_land_mesh.normals.push_back(to_cy_dir(sv.nx, sv.ny, sv.nz));
                    terrain_land_mesh.uv0.push_back({std::clamp((sv.px - t_min_x) * t_inv_x, 0.0f, 1.0f),
                                                     std::clamp((sv.pz - t_min_z) * t_inv_z, 0.0f, 1.0f)});
                    return di;
                };
                terrain_land_mesh.indices.push_back(push_tv(i0));
                terrain_land_mesh.indices.push_back(push_tv(i1));
                terrain_land_mesh.indices.push_back(push_tv(i2));
                continue;
            }

            const uint32_t qr = static_cast<uint32_t>(std::clamp(mr * 2.99f, 0.0f, 2.99f));
            const uint32_t qg = static_cast<uint32_t>(std::clamp(mg * 2.99f, 0.0f, 2.99f));
            const uint32_t qb = static_cast<uint32_t>(std::clamp(mb * 2.99f, 0.0f, 2.99f));
            const uint32_t key = (static_cast<uint32_t>(mid) << 8u) | (qr << 4u) | (qg << 2u) | qb;

            auto& b = buckets[key];
            b.mat_id = mid;
            b.r_sum += static_cast<double>(mr);
            b.g_sum += static_cast<double>(mg);
            b.b_sum += static_cast<double>(mb);
            ++b.tri_count;

            auto push_v = [&](uint32_t src_idx) -> uint32_t {
                auto it = b.remap.find(src_idx);
                if (it != b.remap.end()) return it->second;
                const auto& sv = verts[src_idx];
                const uint32_t dst_idx = static_cast<uint32_t>(b.mesh.positions.size());
                b.remap.emplace(src_idx, dst_idx);
                b.mesh.positions.push_back(to_cy_pos_f32(sv.px, sv.py, sv.pz));
                b.mesh.normals.push_back(to_cy_dir(sv.nx, sv.ny, sv.nz));
                // Architectural world-scale tiling UVs (0.12 = ~8m per PBR tile!)
                const float uv_scale = (mid == 1 || mid == 2) ? 0.14f : ((mid == 3 || mid == 4 || mid == 5) ? 0.10f : 0.25f);
                b.mesh.uv0.push_back({sv.u * uv_scale, sv.v * uv_scale});
                return dst_idx;
            };
            b.mesh.indices.push_back(push_v(i0));
            b.mesh.indices.push_back(push_v(i1));
            b.mesh.indices.push_back(push_v(i2));
        }
    }

    // Upload the continuous 512x512 textured Land Terrain CyprismeAsset!
    if (has_terrain && terrain_land_mesh.indices.size() >= 3 && rt.tex_mgr) {
        std::vector<uint8_t> t_alb, t_nrm;
        build_continuous_terrain_textures(verts, inds, t_min_x, t_max_x, t_min_z, t_max_z, 512u, t_alb, t_nrm);
        auto ta_res = rt.tex_mgr->createTextureRgba8(512u, 512u, t_alb, /*srgb=*/true, /*mips=*/true, /*streamable=*/false, "TerrainBiomeAlbedo");
        auto tn_res = rt.tex_mgr->createTextureRgba8(512u, 512u, t_nrm, /*srgb=*/false, /*mips=*/true, /*streamable=*/false, "TerrainBiomeNormal");

        const float wet = std::clamp(opts.rain_wetness, 0.0f, 1.0f);
        cyveyl::scene::MaterialBuilder tmb;
        tmb.baseColor(1.0f, 1.0f, 1.0f).roughness(std::max(0.28f, 0.88f - wet * 0.42f)).diffuseRoughness(0.60f);
        if (wet > 0.1f) tmb.coat(wet * 0.45f, 0.16f);
        const uint32_t samp = rt.tex_mgr->defaultPbrSamplerIndex();
        if (ta_res.isOk()) {
            rt.terrain_albedo_h = ta_res.value();
            tmb.albedoTexture(rt.tex_mgr->bindlessIndex(rt.terrain_albedo_h), samp);
            ++scene_pbr_tex;
        }
        if (tn_res.isOk()) {
            rt.terrain_normal_h = tn_res.value();
            tmb.normalTexture(rt.tex_mgr->bindlessIndex(rt.terrain_normal_h), 0.70f, samp);
            ++scene_pbr_tex;
        }

        terrain_land_mesh.materials.push_back({"TerrainBiome", cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
        terrain_land_mesh.submeshes.push_back({0u, 0u, static_cast<uint32_t>(terrain_land_mesh.indices.size())});
        auto cooked = cyprisme::cookMesh(terrain_land_mesh, cook_cfg);
        if (cooked.isOk()) {
            auto asset = std::move(cooked).takeValue().asset;
            if (asset.totalResidentMeshlets() > 0u) {
                const uint32_t mat_id = scene.addMaterial(tmb.build());
                auto mh = scene.uploadAsset(asset, "SeedxelTerrainLand");
                if (mh.isOk()) {
                    total_meshlets += static_cast<std::size_t>(asset.totalResidentMeshlets());
                    total_verts += terrain_land_mesh.positions.size();
                    total_tris += terrain_land_mesh.indices.size() / 3;
                    (void)scene.addInstance({mh.value(), {0.0, 0.0, 0.0}, cyskalyr::Quat::identity(), {1, 1, 1}, mat_id});
                }
            }
        }
    }

    // Upload all remaining OpenPBR textured buckets (Water, Roads, Sidewalks, Buildings, Glass, Roofs, Fractures, Rebar)
    uint32_t b_idx = 0;
    for (auto& [key, b] : buckets) {
        if (b.mesh.indices.size() < 3 || b.mesh.positions.size() < 3) continue;
        b.mesh.materials.push_back({"Mat_" + std::to_string(b_idx), cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
        b.mesh.submeshes.push_back({0u, 0u, static_cast<uint32_t>(b.mesh.indices.size())});
        auto cooked = cyprisme::cookMesh(b.mesh, cook_cfg);
        if (!cooked.isOk()) continue;
        auto asset = std::move(cooked).takeValue().asset;
        if (asset.totalResidentMeshlets() == 0u) continue;

        const float inv_t = 1.0f / static_cast<float>(std::max<std::size_t>(1, b.tri_count));
        const uint32_t mat_handle = scene.addMaterial(
            make_openpbr_material(rt, b.mat_id,
                                  static_cast<float>(b.r_sum) * inv_t,
                                  static_cast<float>(b.g_sum) * inv_t,
                                  static_cast<float>(b.b_sum) * inv_t,
                                  opts.time_of_day, opts.rain_wetness));
        auto mesh_res = scene.uploadAsset(asset, "SeedxelBucket_" + std::to_string(b_idx));
        if (!mesh_res.isOk()) continue;

        total_meshlets += static_cast<std::size_t>(asset.totalResidentMeshlets());
        total_verts += b.mesh.positions.size();
        total_tris += b.mesh.indices.size() / 3;
        (void)scene.addInstance({mesh_res.value(), {0.0, 0.0, 0.0}, cyskalyr::Quat::identity(), {1, 1, 1}, mat_handle});
        ++b_idx;
    }

    // 2. Massive GPU Indirect Instancing for procedural trees (with textured foliage & seasonal overrides!)
    if (!gpu_instances.empty() && !inst_verts.empty() && inst_inds.size() >= 3) {
        cyprisme::RawMesh bark_raw, leaf_raw;
        std::unordered_map<uint32_t, uint32_t> bark_remap, leaf_remap;
        auto push_proto_v = [&](cyprisme::RawMesh& dst, std::unordered_map<uint32_t, uint32_t>& rm, uint32_t si) -> uint32_t {
            auto it = rm.find(si);
            if (it != rm.end()) return it->second;
            const auto& sv = inst_verts[si];
            const uint32_t di = static_cast<uint32_t>(dst.positions.size());
            rm.emplace(si, di);
            dst.positions.push_back(to_cy_pos_f32(sv.px, sv.py, sv.pz));
            dst.normals.push_back(to_cy_dir(sv.nx, sv.ny, sv.nz));
            dst.uv0.push_back({sv.u, sv.v});
            return di;
        };
        for (std::size_t t = 0; t + 2 < inst_inds.size(); t += 3) {
            const uint32_t a = inst_inds[t], b = inst_inds[t + 1], c = inst_inds[t + 2];
            const auto& va = inst_verts[a];
            const bool is_bark = (va.r > va.g * 1.15f && va.py < 4.5f);
            if (is_bark) {
                bark_raw.indices.push_back(push_proto_v(bark_raw, bark_remap, a));
                bark_raw.indices.push_back(push_proto_v(bark_raw, bark_remap, b));
                bark_raw.indices.push_back(push_proto_v(bark_raw, bark_remap, c));
            } else {
                leaf_raw.indices.push_back(push_proto_v(leaf_raw, leaf_remap, a));
                leaf_raw.indices.push_back(push_proto_v(leaf_raw, leaf_remap, b));
                leaf_raw.indices.push_back(push_proto_v(leaf_raw, leaf_remap, c));
            }
        }

        const uint32_t mat_bark = scene.addMaterial(make_openpbr_material(rt, 3, 0.34f, 0.24f, 0.16f, opts.time_of_day, opts.rain_wetness));
        const std::array<uint32_t, 4> leaf_mats = {
            scene.addMaterial(make_openpbr_material(rt, 7, 0.16f, 0.38f, 0.15f, opts.time_of_day, opts.rain_wetness)),
            scene.addMaterial(make_openpbr_material(rt, 7, 0.24f, 0.48f, 0.18f, opts.time_of_day, opts.rain_wetness)),
            scene.addMaterial(make_openpbr_material(rt, 7, 0.72f, 0.40f, 0.14f, opts.time_of_day, opts.rain_wetness)),
            scene.addMaterial(make_openpbr_material(rt, 7, 0.36f, 0.56f, 0.22f, opts.time_of_day, opts.rain_wetness)),
        };

        std::vector<cyveyl::scene::CompactInstanceData> bark_insts, leaf_insts;
        bark_insts.reserve(gpu_instances.size());
        leaf_insts.reserve(gpu_instances.size());
        for (std::size_t i = 0; i < gpu_instances.size(); ++i) {
            const auto& gi = gpu_instances[i];
            const cyskalyr::Vec3 p_cm = to_cy_pos_f32(gi.px, gi.py, gi.pz);
            uint32_t lm = leaf_mats[0];
            if (gi.r > gi.g * 1.15f) lm = leaf_mats[2];
            else if (gi.g > 0.44f) lm = leaf_mats[3];
            else if (gi.g > 0.32f) lm = leaf_mats[1];

            cyveyl::scene::CompactInstanceData cid{};
            cid.posOffset = p_cm;
            cid.scale = gi.scale;
            cid.yawRad = gi.yaw;
            cid.pitchRad = 0.0f;
            cid.seed = static_cast<uint32_t>(i * 2654435761u);

            cid.materialOverride = mat_bark;
            bark_insts.push_back(cid);
            cid.materialOverride = lm;
            leaf_insts.push_back(cid);
        }

        auto submit_tree_batch = [&](cyprisme::RawMesh& rm, uint32_t default_mat,
                                     const std::vector<cyveyl::scene::CompactInstanceData>& list,
                                     const char* name, float wind) {
            if (rm.indices.size() < 3 || rm.positions.size() < 3 || list.empty()) return;
            rm.materials.push_back({name, cyprisme::SurfaceFlags::DefaultOpaque, 0.5f, 0u});
            rm.submeshes.push_back({0u, 0u, static_cast<uint32_t>(rm.indices.size())});
            auto ck = cyprisme::cookMesh(rm, cook_cfg);
            if (!ck.isOk()) return;
            auto asset = std::move(ck).takeValue().asset;
            auto mh = scene.uploadAsset(asset, name);
            if (!mh.isOk()) return;
            total_meshlets += static_cast<std::size_t>(asset.totalResidentMeshlets());
            total_tris += (rm.indices.size() / 3) * list.size();

            cyveyl::scene::MassiveInstanceBatchDesc bdesc{};
            bdesc.mesh = mh.value();
            bdesc.batchOrigin = {0.0, 0.0, 0.0};
            bdesc.materialIndex = default_mat;
            bdesc.maxDrawDistance = 500000.0f;
            bdesc.lod1Distance = 120000.0f;
            bdesc.windStrength = wind;
            bdesc.windFrequency = 1.6f;
            bdesc.debugName = name;
            (void)scene.addMassiveInstanceBatch(bdesc, list);
        };

        submit_tree_batch(bark_raw, mat_bark, bark_insts, "SeedxelTreeBark", 0.0f);
        submit_tree_batch(leaf_raw, leaf_mats[0], leaf_insts, "SeedxelTreeCanopy", 2.0f);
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
    } else if (opts.time_of_day == 2u) {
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

    rt.cached_meshlets = total_meshlets;
    rt.cached_verts = total_verts;
    rt.cached_tris = total_tris;
    rt.cached_pbr_textures = scene_pbr_tex;
}

} // namespace

bool cyveyl_compiled_in() { return true; }

void shutdown_cyveyl_runtime() {
    get_runtime().shutdown();
}

Render3DStats render_scene_cyveyl_rgba8(const std::vector<Vertex3D>& verts,
                                        const std::vector<uint32_t>& inds,
                                        const std::vector<Vertex3D>& inst_verts,
                                        const std::vector<uint32_t>& inst_inds,
                                        const std::vector<InstanceData>& gpu_instances,
                                        const Bounds3f& bounds,
                                        const Camera3D& cam,
                                        const Render3DOptions& opts,
                                        std::vector<uint8_t>& out_rgba8) {
    Render3DStats stats;
    stats.width = opts.width;
    stats.height = opts.height;
    stats.used_camera = cam;
    stats.backend_name = "Cyveyl 2.4.0";

    auto& rt_sys = get_runtime();
    std::lock_guard<std::mutex> lock(rt_sys.mtx);
    if (!rt_sys.ensure_initialized()) {
        stats.error = rt_sys.init_error;
        return stats;
    }
    rt_sys.bind_volk();

    const auto t0 = std::chrono::steady_clock::now();
    auto& device = *rt_sys.device;
    auto& renderer = *rt_sys.renderer;

    cyveyl::renderer::RenderMode target_mode = cyveyl::renderer::RenderMode::RasterPure;
    switch (opts.cyveyl_mode) {
    case CyveylMode::RasterPure:        target_mode = cyveyl::renderer::RenderMode::RasterPure; break;
    case CyveylMode::RasterForward:     target_mode = cyveyl::renderer::RenderMode::RasterForward; break;
    case CyveylMode::Hybrid:            target_mode = cyveyl::renderer::RenderMode::Hybrid; break;
    case CyveylMode::PathTraceRealtime: target_mode = cyveyl::renderer::RenderMode::PathTraceRealtime; break;
    case CyveylMode::PathTraceOffline:  target_mode = cyveyl::renderer::RenderMode::PathTraceOffline; break;
    }
    const bool wants_rt = (target_mode == cyveyl::renderer::RenderMode::Hybrid ||
                           target_mode == cyveyl::renderer::RenderMode::PathTraceRealtime ||
                           target_mode == cyveyl::renderer::RenderMode::PathTraceOffline);
    if (wants_rt && !device.capabilities().hasRayQuery) {
        target_mode = cyveyl::renderer::RenderMode::RasterPure;
    }

    // Persistent GpuScene Cache check (60+ FPS camera orbit with zero Cyprisme recooking!)
    const uint64_t scene_key = compute_scene_fingerprint(verts, inds, gpu_instances, bounds,
                                                         opts.time_of_day, opts.rain_wetness,
                                                         wants_rt && device.capabilities().hasRayQuery);
    const bool is_cache_hit = (rt_sys.cached_scene_key == scene_key && rt_sys.cached_scene != nullptr);
    if (!is_cache_hit) {
        rebuild_cached_gpu_scene(rt_sys, verts, inds, inst_verts, inst_inds, gpu_instances, opts, wants_rt);
        rt_sys.cached_scene_key = scene_key;
    }

    auto& scene = *rt_sys.cached_scene;

    const uint32_t W = std::max(64u, opts.width);
    const uint32_t H = std::max(64u, opts.height);
    if (!rt_sys.ensure_render_target(W, H)) {
        stats.error = "Cyveyl failed to create reusable offscreen target";
        return stats;
    }

    cyveyl::scene::Camera cy_cam;
    const float fov_rad = cam.fov_deg * (3.14159265358979323846f / 180.0f);
    cy_cam.setPerspective(fov_rad, W, H, std::max(10.0f, cam.near_plane * kMetersToCm));
    cy_cam.setJitterEnabled(false);
    const Vec3f eye_m = cam.eye_position();
    cy_cam.lookAt(to_cy_pos_f64(eye_m), to_cy_pos_f64(cam.target), cyskalyr::Vec3{0.0f, 0.0f, 1.0f});

    cyveyl::renderer::RenderTargetDesc rtd{};
    rtd.colorTarget = rt_sys.target_tex;
    rtd.extent = {W, H};
    rtd.format = cyveyl::rhi::Format::RGBA8_UNORM;
    rtd.initialLayout = cyveyl::rhi::TextureLayout::Undefined;
    rtd.finalLayout = cyveyl::rhi::TextureLayout::TransferSrc;

    cyveyl::renderer::RenderSettings rs{};
    rs.mode = target_mode;
    rs.toneMapper = cyveyl::renderer::ToneMapOperator::AgX;
    rs.enableShadows = opts.enable_shadows;
    rs.enableGtao = true;
    rs.enableTaa = false;
    rs.enableBloom = true;
    rs.bloomIntensity = (opts.time_of_day == 2u) ? 0.34f : 0.14f;
    rs.enableAutoExposure = false;
    rs.exposureBias = (opts.time_of_day == 2u) ? 0.55f : 0.05f;
    rs.enableMultiScaleAtmosphere = false; // Use our GPU-prefiltered HDR Skybox & IBL!
    rs.enableVolumetricFog = opts.enable_volumetric_fog;
    rs.enableVolumetricClouds = opts.enable_volumetric_clouds;
    rs.enableDdgi = opts.enable_ddgi && device.capabilities().hasRayQuery;
    rs.framesInFlight = 1u;
    rs.maxBounces = 4u;
    if (opts.mode == 1u) rs.debugView = cyveyl::debug::DebugViewMode::WorldNormal;
    else if (opts.mode == 2u) rs.debugView = cyveyl::debug::DebugViewMode::DepthLinear;

    const uint32_t frame_iters =
        (target_mode == cyveyl::renderer::RenderMode::PathTraceOffline)
            ? std::clamp(opts.pathtrace_spp, 1u, 64u)
            : ((target_mode == cyveyl::renderer::RenderMode::PathTraceRealtime) ? 4u : 1u);

    renderer.resetTemporalHistory();
    bool render_ok = true;
    for (uint32_t fi = 0; fi < frame_iters; ++fi) {
        rs.resetAccumulation = (fi == 0u);
        const auto st = renderer.renderFrame(scene, cy_cam, rtd, rs);
        if (!st.isOk()) {
            render_ok = false;
            stats.error = "Cyveyl renderFrame failed";
            break;
        }
        rtd.initialLayout = cyveyl::rhi::TextureLayout::TransferSrc;
    }

    if (render_ok) {
        auto cmd_res = device.beginCommandList(cyveyl::rhi::QueueType::Graphics);
        if (cmd_res.isOk()) {
            auto cmd = std::move(cmd_res).takeValue();
            cyveyl::rhi::BufferTextureCopyRegion reg{};
            reg.textureExtent = {W, H, 1u};
            cmd->copyTextureToBuffer(rt_sys.target_tex, cyveyl::rhi::TextureLayout::TransferSrc, rt_sys.readback_buf, reg);
            (void)device.submitAndWait(std::move(cmd));

            const auto binfo = device.bufferInfo(rt_sys.readback_buf);
            if (binfo.isOk() && binfo.value().mappedData != nullptr) {
                out_rgba8.resize(static_cast<std::size_t>(W) * H * 4u);
                std::memcpy(out_rgba8.data(), binfo.value().mappedData, out_rgba8.size());
                for (std::size_t i = 3; i < out_rgba8.size(); i += 4) out_rgba8[i] = 255u;
            } else {
                render_ok = false;
                stats.error = "Cyveyl failed to map readback buffer";
            }
        } else {
            render_ok = false;
            stats.error = "Cyveyl failed to record readback command list";
        }
    }

    // Accurate frustum visibility telemetry for massive instanced foliage
    std::size_t frustum_visible = 0;
    if (!gpu_instances.empty()) {
        const Vec3f eye = cam.eye_position();
        const Vec3f fwd = normalize(cam.target - eye);
        const Vec3f right = normalize(Vec3f{fwd.z, 0.0f, -fwd.x});
        const Vec3f up = normalize(Vec3f{
            right.y * fwd.z - right.z * fwd.y,
            right.z * fwd.x - right.x * fwd.z,
            right.x * fwd.y - right.y * fwd.x,
        });
        const float aspect = static_cast<float>(W) / static_cast<float>(std::max(1u, H));
        const float tan_hy = std::tan(fov_rad * 0.5f);
        const float tan_hx = tan_hy * aspect;
        for (const auto& gi : gpu_instances) {
            const Vec3f rel{gi.px - eye.x, gi.py + gi.scale * 3.0f - eye.y, gi.pz - eye.z};
            const float z = rel.x * fwd.x + rel.y * fwd.y + rel.z * fwd.z;
            const float rad = gi.scale * 4.5f;
            if (z + rad < cam.near_plane || z - rad > cam.far_plane) continue;
            const float x = rel.x * right.x + rel.y * right.y + rel.z * right.z;
            const float y = rel.x * up.x + rel.y * up.y + rel.z * up.z;
            if (std::abs(x) <= z * tan_hx + rad && std::abs(y) <= z * tan_hy + rad) {
                ++frustum_visible;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats.ok = render_ok;
    stats.vertices = rt_sys.cached_verts;
    stats.triangles = rt_sys.cached_tris;
    stats.instances_submitted = gpu_instances.size();
    stats.instances_visible = frustum_visible;
    stats.used_shadows = opts.enable_shadows && (opts.mode == 0u);
    stats.used_indirect_instancing = !gpu_instances.empty();
    stats.used_cyveyl = true;
    stats.used_ray_tracing = (target_mode == cyveyl::renderer::RenderMode::Hybrid ||
                              target_mode == cyveyl::renderer::RenderMode::PathTraceRealtime ||
                              target_mode == cyveyl::renderer::RenderMode::PathTraceOffline);
    stats.cache_hit = is_cache_hit;
    stats.bound_pbr_textures = rt_sys.cached_pbr_textures;
    stats.cyprisme_meshlets = rt_sys.cached_meshlets;
    stats.cyveyl_mode_name = cyveyl_mode_str(target_mode);
    stats.gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return stats;
}

#else

bool cyveyl_compiled_in() { return false; }
void shutdown_cyveyl_runtime() {}

Render3DStats render_scene_cyveyl_rgba8(const std::vector<Vertex3D>&,
                                        const std::vector<uint32_t>&,
                                        const std::vector<Vertex3D>&,
                                        const std::vector<uint32_t>&,
                                        const std::vector<InstanceData>&,
                                        const Bounds3f&,
                                        const Camera3D&,
                                        const Render3DOptions&,
                                        std::vector<uint8_t>&) {
    Render3DStats s;
    s.ok = false;
    s.error = "Seedxel was built without Cyveyl (SEEDXEL_HAS_CYVEYL=0)";
    return s;
}

#endif

} // namespace sx::viewport::detail
