#include "viewport_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>

namespace sx::viewport::detail {

namespace {

constexpr uint32_t kViews = 4; // camera + 3 shadow cascades
constexpr uint32_t kCullGroupSize = 64;
constexpr uint32_t kMaxGroups = 65535;

struct Mat4 {
    float m[16]{}; // Column-major for Vulkan/Slang
};

Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 o{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            o.m[col * 4 + row] =
                a.m[0 * 4 + row] * b.m[col * 4 + 0] +
                a.m[1 * 4 + row] * b.m[col * 4 + 1] +
                a.m[2 * 4 + row] * b.m[col * 4 + 2] +
                a.m[3 * 4 + row] * b.m[col * 4 + 3];
        }
    }
    return o;
}

// General 4x4 matrix inverse (Gauss-Jordan on column-major Mat4) for sky ray reconstruction
Mat4 mat4_inverse(const Mat4& in) {
    double a[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) a[r][c] = static_cast<double>(in.m[c * 4 + r]);
        a[r][r + 4] = 1.0;
    }
    for (int i = 0; i < 4; ++i) {
        int pivot = i;
        for (int r = i + 1; r < 4; ++r) {
            if (std::abs(a[r][i]) > std::abs(a[pivot][i])) pivot = r;
        }
        if (std::abs(a[pivot][i]) < 1e-12) return Mat4{};
        if (pivot != i) {
            for (int c = 0; c < 8; ++c) std::swap(a[i][c], a[pivot][c]);
        }
        const double inv = 1.0 / a[i][i];
        for (int c = 0; c < 8; ++c) a[i][c] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == i) continue;
            const double f = a[r][i];
            for (int c = 0; c < 8; ++c) a[r][c] -= f * a[i][c];
        }
    }
    Mat4 out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) out.m[c * 4 + r] = static_cast<float>(a[r][c + 4]);
    }
    return out;
}

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

float dot3(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Mat4 look_at(const Vec3f& eye, const Vec3f& target, const Vec3f& up) {
    const Vec3f f = normalize(target - eye);
    const Vec3f s = normalize(cross3(f, up));
    const Vec3f u = cross3(s, f);

    Mat4 r{};
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -dot3(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -dot3(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  dot3(f, eye);
    r.m[3] = 0.0f; r.m[7] = 0.0f; r.m[11] = 0.0f; r.m[15] = 1.0f;
    return r;
}

Mat4 perspective_vulkan(float fov_deg, float aspect, float zn, float zf) {
    const float rad = fov_deg * 3.14159265f / 180.0f;
    const float f = 1.0f / std::tan(rad * 0.5f);
    Mat4 r{};
    r.m[0] = f / std::max(0.01f, aspect);
    r.m[5] = -f; // Flip Y for Vulkan clip space
    r.m[10] = zf / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = (zf * zn) / (zn - zf);
    return r;
}

Mat4 ortho_vulkan(float l, float r_val, float b, float t, float zn, float zf) {
    Mat4 o{};
    o.m[0]  = 2.0f / (r_val - l);
    o.m[5]  = -2.0f / (t - b);
    o.m[10] = -1.0f / (zf - zn);
    o.m[12] = -(r_val + l) / (r_val - l);
    o.m[13] = (t + b) / (t - b);
    o.m[14] = -zn / (zf - zn);
    o.m[15] = 1.0f;
    return o;
}

void extract_frustum_planes(const Mat4& vp, float out_planes[6][4]) {
    auto row = [&](int r) -> std::array<float, 4> {
        return {vp.m[0 * 4 + r], vp.m[1 * 4 + r], vp.m[2 * 4 + r], vp.m[3 * 4 + r]};
    };
    const auto r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
    float raw[6][4] = {
        {r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]},
        {r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]},
        {r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]},
        {r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]},
        {r2[0],         r2[1],         r2[2],         r2[3]},
        {r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]},
    };
    for (int i = 0; i < 6; ++i) {
        const float len = std::sqrt(raw[i][0] * raw[i][0] + raw[i][1] * raw[i][1] + raw[i][2] * raw[i][2]);
        const float inv = (len > 1e-6f) ? (1.0f / len) : 1.0f;
        for (int k = 0; k < 4; ++k) out_planes[i][k] = raw[i][k] * inv;
    }
}

// Uniform blocks shared with the shaders of the same names.
struct alignas(16) SceneUniforms {
    Mat4 view_proj;
    Mat4 light_view_proj;
    Mat4 inv_view_proj;
    float sun_and_mode[4];
    float cam_and_fog[4];
    float shadow_params[4]; // x=enabled, y=bias, z=texelSize, w=strength
    float env_params[4];    // x=time_of_day (0=Day,1=Sunset,2=Night), y=rain_wetness, z=exposure
    Mat4 light_view_proj0;  // close cascade
    Mat4 light_view_proj1;  // middle cascade
    float wind[4];          // xy = direction in (x, z) times strength, z = seconds
};

struct alignas(16) CullUniforms {
    float planes[kViews][6][4];
    float cam_and_scale[4];
    uint32_t total_instances;
    uint32_t prototype_count;
    uint32_t view_count;
    float wind_reach;
};

struct alignas(16) CullPrototype {
    float center_radius[4];
    uint32_t first_instance;
    uint32_t lod_count;
    uint32_t pad[2];
};

struct alignas(16) PostUniforms {
    uint32_t width, height, mode, time_of_day;
    float bloom_thresh, bloom_strength, exposure, rain_wetness;
    float near_plane, far_plane, pad0, pad1;
};

struct DrawPush {
    uint32_t cascade_index;
    uint32_t first_visible;
};

// Lives as long as its device (GpuDevice::set_attachment): pipelines, targets and scene buffers are created once
// and reused by every frame. Rendering is synchronous, hence one lock and one set of descriptors.
class NativeRenderer {
public:
    explicit NativeRenderer(gpu::GpuDevice& device) : d_(device), vk_(device.vk) {}

    ~NativeRenderer() {
        scenes_.clear();
        destroy_targets();
        for (Buffer* b : {&ubo_scene_, &ubo_cull_, &ubo_post_, &pixels_, &pixels_host_}) destroy(*b);
        for (VkPipeline p : {sky_, scene_static_, scene_instanced_, shadow_static_, shadow_instanced_, cull_, post_}) {
            if (p) vk_.vkDestroyPipeline(d_.device, p, nullptr);
        }
        for (VkPipelineLayout l : {scene_pl_, cull_pl_, post_pl_}) {
            if (l) vk_.vkDestroyPipelineLayout(d_.device, l, nullptr);
        }
        if (pool_) vk_.vkDestroyDescriptorPool(d_.device, pool_, nullptr);
        for (VkDescriptorSetLayout l : {scene_dsl_, cull_dsl_, post_dsl_}) {
            if (l) vk_.vkDestroyDescriptorSetLayout(d_.device, l, nullptr);
        }
        for (VkSampler s : {nearest_, linear_}) {
            if (s) vk_.vkDestroySampler(d_.device, s, nullptr);
        }
        for (VkRenderPass r : {main_rp_, shadow_rp_}) {
            if (r) vk_.vkDestroyRenderPass(d_.device, r, nullptr);
        }
    }

    NativeRenderer(const NativeRenderer&) = delete;
    NativeRenderer& operator=(const NativeRenderer&) = delete;

    std::mutex& mutex() { return mutex_; }

    void render(const std::shared_ptr<const SceneMesh>& scene, const graph::EvalContext& ctx, const Camera3D& cam,
                const Render3DOptions& opts, std::vector<uint8_t>* out_rgba8, VkImage out_image, Render3DStats& stats);

private:
    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = nullptr;
        void* mapped = nullptr;
        VkDeviceSize size = 0;
    };

    struct Image {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation allocation = nullptr;
        VkImageView view = VK_NULL_HANDLE;
    };

    struct GpuScene {
        NativeRenderer* owner = nullptr;
        uint64_t hash = 0;
        std::size_t bytes = 0;
        uint32_t index_count = 0;
        uint32_t instance_count = 0;
        uint32_t prototype_count = 0;
        Buffer vertices, indices, proto_vertices, proto_indices;
        Buffer instances, prototypes, visible, draws_template, draws, draws_host;

        ~GpuScene() {
            for (Buffer* b : {&vertices, &indices, &proto_vertices, &proto_indices, &instances, &prototypes, &visible,
                              &draws_template, &draws, &draws_host}) {
                owner->destroy(*b);
            }
        }
    };

    bool check(VkResult r, const char* what, std::string* err) { return d_.check(r, what, err); }

    void destroy(Buffer& b) {
        if (b.buffer) vmaDestroyBuffer(d_.allocator, b.buffer, b.allocation);
        b = {};
    }

    void destroy(Image& i) {
        if (i.view) vk_.vkDestroyImageView(d_.device, i.view, nullptr);
        if (i.image) vmaDestroyImage(d_.allocator, i.image, i.allocation);
        i = {};
    }

    enum class Memory { Device, Upload, Readback };

    bool create_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, Memory memory, Buffer& out, std::string* err) {
        destroy(out);
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = std::max<VkDeviceSize>(bytes, 64u);
        info.usage = usage;
        VmaAllocationCreateInfo alloc{};
        alloc.usage = memory == Memory::Device ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE : VMA_MEMORY_USAGE_AUTO;
        if (memory == Memory::Upload) {
            alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        } else if (memory == Memory::Readback) {
            alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        }
        VmaAllocationInfo allocated{};
        if (!check(vmaCreateBuffer(d_.allocator, &info, &alloc, &out.buffer, &out.allocation, &allocated),
                   "vmaCreateBuffer(viewport)", err)) {
            return false;
        }
        out.mapped = allocated.pMappedData;
        out.size = info.size;
        return true;
    }

    bool create_image(uint32_t w, uint32_t h, VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                      Image& out, std::string* err) {
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = format;
        info.extent = {w, h, 1};
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = usage | VK_IMAGE_USAGE_SAMPLED_BIT;
        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (!check(vmaCreateImage(d_.allocator, &info, &alloc, &out.image, &out.allocation, nullptr),
                   "vmaCreateImage(viewport)", err)) {
            return false;
        }
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.image = out.image;
        view.format = format;
        view.subresourceRange = {aspect, 0, 1, 0, 1};
        return check(vk_.vkCreateImageView(d_.device, &view, nullptr, &out.view), "vkCreateImageView(viewport)", err);
    }

    bool create_render_passes(std::string* err);
    bool create_layouts(std::string* err);
    bool create_pipelines(const gpu::VulkanContext& ctx, std::string* err);
    bool create_graphics_pipeline(const gpu::VulkanContext& ctx, const char* vs_file, const char* vs_entry,
                                  const char* fs_file, VkRenderPass pass, bool sky, VkPipeline& out, std::string* err);
    bool create_compute_pipeline(const gpu::VulkanContext& ctx, const char* file, VkPipelineLayout layout,
                                 VkPipeline& out, std::string* err);
    bool ensure_ready(const gpu::VulkanContext& ctx, std::string* err);
    bool ensure_targets(uint32_t w, uint32_t h, uint32_t shadow, std::string* err);
    void destroy_targets();
    GpuScene* ensure_scene(const SceneMesh& scene, bool* hit, std::string* err);
    void write_descriptors(const GpuScene& scene);

    gpu::GpuDevice& d_;
    const gpu::DeviceFunctions& vk_;
    std::mutex mutex_;
    bool ready_ = false;

    VkRenderPass main_rp_ = VK_NULL_HANDLE, shadow_rp_ = VK_NULL_HANDLE;
    VkSampler nearest_ = VK_NULL_HANDLE, linear_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout scene_dsl_ = VK_NULL_HANDLE, cull_dsl_ = VK_NULL_HANDLE, post_dsl_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet scene_ds_ = VK_NULL_HANDLE, cull_ds_ = VK_NULL_HANDLE, post_ds_ = VK_NULL_HANDLE;
    VkPipelineLayout scene_pl_ = VK_NULL_HANDLE, cull_pl_ = VK_NULL_HANDLE, post_pl_ = VK_NULL_HANDLE;
    VkPipeline sky_ = VK_NULL_HANDLE, scene_static_ = VK_NULL_HANDLE, scene_instanced_ = VK_NULL_HANDLE;
    VkPipeline shadow_static_ = VK_NULL_HANDLE, shadow_instanced_ = VK_NULL_HANDLE;
    VkPipeline cull_ = VK_NULL_HANDLE, post_ = VK_NULL_HANDLE;

    uint32_t width_ = 0, height_ = 0, shadow_size_ = 0;
    Image color_, depth_, shadow_;
    VkFramebuffer main_fb_ = VK_NULL_HANDLE, shadow_fb_ = VK_NULL_HANDLE;
    Buffer ubo_scene_, ubo_cull_, ubo_post_, pixels_, pixels_host_;

    std::deque<std::unique_ptr<GpuScene>> scenes_; // most recent first
};

bool NativeRenderer::create_render_passes(std::string* err) {
    constexpr VkPipelineStageFlags kDepthStages =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    const auto attachment = [](VkFormat format) {
        VkAttachmentDescription a{};
        a.format = format;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        a.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        return a;
    };

    // The first dependency orders the layout transition after the previous frame has read the image, the second
    // one makes the result visible to the pass that samples it.
    const VkAttachmentDescription shadow = attachment(VK_FORMAT_D32_SFLOAT);
    const VkAttachmentReference shadow_ref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.pDepthStencilAttachment = &shadow_ref;
    const VkSubpassDependency shadow_deps[2] = {
        {VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, kDepthStages,
         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, 0},
        {0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, 0},
    };
    VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &shadow, 1, &subpass, 2, shadow_deps};
    if (!check(vk_.vkCreateRenderPass(d_.device, &info, nullptr, &shadow_rp_), "vkCreateRenderPass(shadow)", err)) return false;

    const VkAttachmentDescription main[2] = {attachment(VK_FORMAT_R16G16B16A16_SFLOAT), attachment(VK_FORMAT_D32_SFLOAT)};
    const VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference depth_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;
    subpass.pDepthStencilAttachment = &depth_ref;
    constexpr VkAccessFlags kWrites = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkPipelineStageFlags kMainStages = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | kDepthStages;
    const VkSubpassDependency main_deps[2] = {
        {VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | kMainStages, kMainStages, kWrites,
         kWrites | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT, 0},
        {0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kWrites, VK_ACCESS_SHADER_READ_BIT, 0},
    };
    info.attachmentCount = 2;
    info.pAttachments = main;
    info.pDependencies = main_deps;
    return check(vk_.vkCreateRenderPass(d_.device, &info, nullptr, &main_rp_), "vkCreateRenderPass(main)", err);
}

bool NativeRenderer::create_layouts(std::string* err) {
    constexpr VkShaderStageFlags kVs = VK_SHADER_STAGE_VERTEX_BIT, kFs = VK_SHADER_STAGE_FRAGMENT_BIT,
                                 kCs = VK_SHADER_STAGE_COMPUTE_BIT;
    constexpr VkDescriptorType kImage = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kStorage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                               kUniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    const auto layout = [&](std::initializer_list<VkDescriptorSetLayoutBinding> bindings, VkDescriptorSetLayout& out) {
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0,
                                             static_cast<uint32_t>(bindings.size()), bindings.begin()};
        return check(vk_.vkCreateDescriptorSetLayout(d_.device, &info, nullptr, &out), "vkCreateDescriptorSetLayout", err);
    };
    if (!layout({{0, kImage, 1, kFs, nullptr}, {1, kStorage, 1, kVs, nullptr}, {2, kUniform, 1, kVs | kFs, nullptr},
                 {3, kStorage, 1, kVs, nullptr}}, scene_dsl_) ||
        !layout({{0, kStorage, 1, kCs, nullptr}, {1, kStorage, 1, kCs, nullptr}, {2, kStorage, 1, kCs, nullptr},
                 {3, kUniform, 1, kCs, nullptr}, {4, kStorage, 1, kCs, nullptr}}, cull_dsl_) ||
        !layout({{0, kImage, 1, kCs, nullptr}, {1, kStorage, 1, kCs, nullptr}, {2, kUniform, 1, kCs, nullptr},
                 {3, kImage, 1, kCs, nullptr}}, post_dsl_)) {
        return false;
    }
    const VkDescriptorPoolSize sizes[3] = {{kImage, 3}, {kStorage, 7}, {kUniform, 3}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 3, 3, sizes};
    if (!check(vk_.vkCreateDescriptorPool(d_.device, &pool, nullptr, &pool_), "vkCreateDescriptorPool", err)) return false;
    const VkDescriptorSetLayout layouts[3] = {scene_dsl_, cull_dsl_, post_dsl_};
    VkDescriptorSet sets[3]{};
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool_, 3, layouts};
    if (!check(vk_.vkAllocateDescriptorSets(d_.device, &alloc, sets), "vkAllocateDescriptorSets", err)) return false;
    scene_ds_ = sets[0];
    cull_ds_ = sets[1];
    post_ds_ = sets[2];

    const auto pipeline_layout = [&](const VkDescriptorSetLayout& set, bool push, VkPipelineLayout& out) {
        const VkPushConstantRange range{kVs, 0, sizeof(DrawPush)};
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set, push ? 1u : 0u,
                                        push ? &range : nullptr};
        return check(vk_.vkCreatePipelineLayout(d_.device, &info, nullptr, &out), "vkCreatePipelineLayout", err);
    };
    if (!pipeline_layout(scene_dsl_, true, scene_pl_) || !pipeline_layout(cull_dsl_, false, cull_pl_) ||
        !pipeline_layout(post_dsl_, false, post_pl_)) {
        return false;
    }

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.addressModeU = sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    if (!check(vk_.vkCreateSampler(d_.device, &sampler, nullptr, &nearest_), "vkCreateSampler", err)) return false;
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.addressModeU = sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    return check(vk_.vkCreateSampler(d_.device, &sampler, nullptr, &linear_), "vkCreateSampler", err);
}

bool NativeRenderer::create_graphics_pipeline(const gpu::VulkanContext& ctx, const char* vs_file, const char* vs_entry,
                                              const char* fs_file, VkRenderPass pass, bool sky, VkPipeline& out,
                                              std::string* err) {
    const auto module = [&](const char* file, VkShaderModule& m) {
        const auto code = ctx.load_shader(file, err);
        if (!code) return false;
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code->size() * 4u, code->data()};
        return check(vk_.vkCreateShaderModule(d_.device, &info, nullptr, &m), "vkCreateShaderModule", err);
    };
    const bool depth_only = fs_file == nullptr;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    bool ok = module(vs_file, vs) && (depth_only || module(fs_file, fs));
    if (ok) {
        const VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, vs_entry, nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "fragmentMain", nullptr},
        };
        const VkVertexInputBindingDescription binding{0, sizeof(Vertex3D), VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription attributes[4] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
            {2, 0, VK_FORMAT_R32G32B32_SFLOAT, 24},
            {3, 0, VK_FORMAT_R32G32B32_SFLOAT, 36},
        };
        VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        if (!sky) {
            vertex_input.vertexBindingDescriptionCount = 1;
            vertex_input.pVertexBindingDescriptions = &binding;
            vertex_input.vertexAttributeDescriptionCount = 4;
            vertex_input.pVertexAttributeDescriptions = attributes;
        }
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.depthBiasEnable = depth_only ? VK_TRUE : VK_FALSE;
        raster.depthBiasConstantFactor = depth_only ? 1.4f : 0.0f;
        raster.depthBiasSlopeFactor = depth_only ? 1.65f : 0.0f;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = depth.depthWriteEnable = sky ? VK_FALSE : VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState blend_attachment{};
        blend_attachment.colorWriteMask = 0xFu;
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = depth_only ? 0u : 1u;
        blend.pAttachments = depth_only ? nullptr : &blend_attachment;
        const VkDynamicState dynamic_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        const VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dynamic_states};

        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        info.stageCount = depth_only ? 1u : 2u;
        info.pStages = stages;
        info.pVertexInputState = &vertex_input;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
        info.layout = scene_pl_;
        info.renderPass = pass;
        ok = check(vk_.vkCreateGraphicsPipelines(d_.device, d_.pipeline_cache, 1, &info, nullptr, &out),
                   "vkCreateGraphicsPipelines", err);
    }
    if (vs) vk_.vkDestroyShaderModule(d_.device, vs, nullptr);
    if (fs) vk_.vkDestroyShaderModule(d_.device, fs, nullptr);
    return ok;
}

bool NativeRenderer::create_compute_pipeline(const gpu::VulkanContext& ctx, const char* file, VkPipelineLayout layout,
                                             VkPipeline& out, std::string* err) {
    const auto code = ctx.load_shader(file, err);
    if (!code) return false;
    VkShaderModule module = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code->size() * 4u, code->data()};
    if (!check(vk_.vkCreateShaderModule(d_.device, &shader, nullptr, &module), "vkCreateShaderModule", err)) return false;
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "computeMain", nullptr};
    info.layout = layout;
    const bool ok = check(vk_.vkCreateComputePipelines(d_.device, d_.pipeline_cache, 1, &info, nullptr, &out),
                          "vkCreateComputePipelines", err);
    vk_.vkDestroyShaderModule(d_.device, module, nullptr);
    return ok;
}

bool NativeRenderer::create_pipelines(const gpu::VulkanContext& ctx, std::string* err) {
    return create_graphics_pipeline(ctx, "sky_dome.vert.spv", "vertexMain", "sky_dome.frag.spv", main_rp_, true, sky_, err) &&
           create_graphics_pipeline(ctx, "viewport_3d.vert.spv", "vertexMain", "viewport_3d.frag.spv", main_rp_, false, scene_static_, err) &&
           create_graphics_pipeline(ctx, "viewport_3d_instanced.vert.spv", "vertexInstancedMain", "viewport_3d.frag.spv", main_rp_, false, scene_instanced_, err) &&
           create_graphics_pipeline(ctx, "shadow_depth.vert.spv", "vertexMain", nullptr, shadow_rp_, false, shadow_static_, err) &&
           create_graphics_pipeline(ctx, "shadow_depth_instanced.vert.spv", "vertexInstancedMain", nullptr, shadow_rp_, false, shadow_instanced_, err) &&
           create_compute_pipeline(ctx, "instance_cull.comp.spv", cull_pl_, cull_, err) &&
           create_compute_pipeline(ctx, "bloom_post.comp.spv", post_pl_, post_, err);
}

bool NativeRenderer::ensure_ready(const gpu::VulkanContext& ctx, std::string* err) {
    if (ready_) return true;
    ready_ = create_render_passes(err) && create_layouts(err) && create_pipelines(ctx, err) &&
             create_buffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::Upload, ubo_scene_, err) &&
             create_buffer(sizeof(CullUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::Upload, ubo_cull_, err) &&
             create_buffer(sizeof(PostUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::Upload, ubo_post_, err);
    if (ready_) d_.save_pipeline_cache();
    return ready_;
}

void NativeRenderer::destroy_targets() {
    for (VkFramebuffer* f : {&main_fb_, &shadow_fb_}) {
        if (*f) vk_.vkDestroyFramebuffer(d_.device, *f, nullptr);
        *f = VK_NULL_HANDLE;
    }
    destroy(color_);
    destroy(depth_);
    destroy(shadow_);
    width_ = height_ = shadow_size_ = 0;
}

bool NativeRenderer::ensure_targets(uint32_t w, uint32_t h, uint32_t shadow, std::string* err) {
    if (w == width_ && h == height_ && shadow == shadow_size_) return true;
    destroy_targets();
    if (!create_image(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, color_, err) ||
        !create_image(w, h, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, depth_, err) ||
        !create_image(shadow, shadow, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, shadow_, err)) {
        destroy_targets();
        return false;
    }
    const VkImageView views[2] = {color_.view, depth_.view};
    const VkFramebufferCreateInfo main{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, main_rp_, 2, views, w, h, 1};
    const VkFramebufferCreateInfo atlas{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, shadow_rp_, 1, &shadow_.view, shadow, shadow, 1};
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(w) * h * 4u;
    if (!check(vk_.vkCreateFramebuffer(d_.device, &main, nullptr, &main_fb_), "vkCreateFramebuffer", err) ||
        !check(vk_.vkCreateFramebuffer(d_.device, &atlas, nullptr, &shadow_fb_), "vkCreateFramebuffer", err) ||
        !create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Device, pixels_, err)) {
        destroy_targets();
        return false;
    }
    destroy(pixels_host_);
    width_ = w;
    height_ = h;
    shadow_size_ = shadow;
    return true;
}

NativeRenderer::GpuScene* NativeRenderer::ensure_scene(const SceneMesh& scene, bool* hit, std::string* err) {
    for (auto it = scenes_.begin(); it != scenes_.end(); ++it) {
        if ((*it)->hash != scene.content_hash) continue;
        auto entry = std::move(*it);
        scenes_.erase(it);
        scenes_.push_front(std::move(entry));
        *hit = true;
        return scenes_.front().get();
    }
    *hit = false;
    // One previous scene is kept for quick A/B switches, unless both would weigh too much.
    constexpr std::size_t kKeepBytes = std::size_t{768} << 20u;
    const std::size_t bytes = scene.byte_size();
    while (!scenes_.empty() && (scenes_.size() >= 2u || scenes_.front()->bytes + bytes > kKeepBytes)) scenes_.pop_back();

    auto gpu = std::make_unique<GpuScene>();
    gpu->owner = this;
    gpu->hash = scene.content_hash;
    gpu->bytes = bytes;
    gpu->index_count = static_cast<uint32_t>(scene.inds.size());
    gpu->instance_count = static_cast<uint32_t>(scene.instances.size());
    gpu->prototype_count = static_cast<uint32_t>(scene.prototypes.size());

    std::vector<Vertex3D> proto_vertices;
    std::vector<uint32_t> proto_indices;
    std::vector<CullPrototype> prototypes;
    std::vector<VkDrawIndexedIndirectCommand> draws;
    if (gpu->instance_count > 0) {
        for (const auto& p : scene.prototypes) {
            CullPrototype c{};
            c.center_radius[0] = p.center.x;
            c.center_radius[1] = p.center.y;
            c.center_radius[2] = p.center.z;
            c.center_radius[3] = p.radius;
            c.first_instance = p.first_instance;
            c.lod_count = static_cast<uint32_t>(p.lods.size());
            prototypes.push_back(c);
            for (uint32_t lod = 0; lod < kMaxLods; ++lod) {
                VkDrawIndexedIndirectCommand cmd{};
                if (lod < p.lods.size()) {
                    cmd.indexCount = p.lods[lod].index_count;
                    cmd.firstIndex = static_cast<uint32_t>(proto_indices.size()) + p.lods[lod].first_index;
                    cmd.vertexOffset = static_cast<int32_t>(proto_vertices.size());
                }
                draws.push_back(cmd);
            }
            proto_vertices.insert(proto_vertices.end(), p.verts.begin(), p.verts.end());
            proto_indices.insert(proto_indices.end(), p.inds.begin(), p.inds.end());
        }
        const auto one_view = draws;
        for (uint32_t v = 1; v < kViews; ++v) draws.insert(draws.end(), one_view.begin(), one_view.end());
    }

    struct Upload {
        Buffer* target;
        const void* data;
        VkDeviceSize bytes;
        VkBufferUsageFlags usage;
    };
    const VkDeviceSize draw_bytes = draws.size() * sizeof(VkDrawIndexedIndirectCommand);
    const Upload uploads[] = {
        {&gpu->vertices, scene.verts.data(), scene.verts.size() * sizeof(Vertex3D), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT},
        {&gpu->indices, scene.inds.data(), scene.inds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT},
        {&gpu->proto_vertices, proto_vertices.data(), proto_vertices.size() * sizeof(Vertex3D), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT},
        {&gpu->proto_indices, proto_indices.data(), proto_indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT},
        {&gpu->instances, scene.instances.data(), scene.instances.size() * sizeof(InstanceData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        {&gpu->prototypes, prototypes.data(), prototypes.size() * sizeof(CullPrototype), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        {&gpu->draws_template, draws.data(), draw_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT},
    };
    VkDeviceSize total = 0;
    for (const auto& u : uploads) {
        if (u.bytes > d_.properties.limits.maxStorageBufferRange && (u.usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
            if (err) *err = "The scene has more instances than this GPU can address";
            return nullptr;
        }
        if (!create_buffer(u.bytes, u.usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Device, *u.target, err)) return nullptr;
        total += u.bytes;
    }
    const VkDeviceSize visible_bytes = static_cast<VkDeviceSize>(gpu->instance_count) * kViews * kMaxLods * sizeof(uint32_t);
    if (visible_bytes > d_.properties.limits.maxStorageBufferRange) {
        if (err) *err = "The scene has more instances than this GPU can address";
        return nullptr;
    }
    if (!create_buffer(visible_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::Device, gpu->visible, err) ||
        !create_buffer(draw_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       Memory::Device, gpu->draws, err) ||
        !create_buffer(draw_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback, gpu->draws_host, err)) {
        return nullptr;
    }

    Buffer staging;
    if (!create_buffer(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Upload, staging, err)) return nullptr;
    VkDeviceSize at = 0;
    for (const auto& u : uploads) {
        if (u.bytes) std::memcpy(static_cast<uint8_t*>(staging.mapped) + at, u.data, u.bytes);
        at += u.bytes;
    }
    vmaFlushAllocation(d_.allocator, staging.allocation, 0, VK_WHOLE_SIZE);
    const bool uploaded = d_.run_commands([&](VkCommandBuffer cmd) {
        VkDeviceSize offset = 0;
        for (const auto& u : uploads) {
            const VkBufferCopy copy{offset, 0, u.bytes};
            if (u.bytes) vk_.vkCmdCopyBuffer(cmd, staging.buffer, u.target->buffer, 1, &copy);
            offset += u.bytes;
        }
        const VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT};
        vk_.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0,
                                 nullptr, 0, nullptr);
    }, nullptr, err);
    destroy(staging);
    if (!uploaded) return nullptr;
    scenes_.push_front(std::move(gpu));
    return scenes_.front().get();
}

void NativeRenderer::write_descriptors(const GpuScene& s) {
    const VkDescriptorImageInfo shadow{nearest_, shadow_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo color{linear_, color_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo depth{nearest_, depth_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const auto whole = [](const Buffer& b) { return VkDescriptorBufferInfo{b.buffer, 0, VK_WHOLE_SIZE}; };
    const VkDescriptorBufferInfo instances = whole(s.instances), visible = whole(s.visible), draws = whole(s.draws),
                                 prototypes = whole(s.prototypes), pixels = whole(pixels_), ubo_scene = whole(ubo_scene_),
                                 ubo_cull = whole(ubo_cull_), ubo_post = whole(ubo_post_);
    const auto image = [](VkDescriptorSet set, uint32_t binding, const VkDescriptorImageInfo& info) {
        return VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, 0, 1,
                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &info, nullptr, nullptr};
    };
    const auto buffer = [](VkDescriptorSet set, uint32_t binding, VkDescriptorType type, const VkDescriptorBufferInfo& info) {
        return VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, 0, 1, type, nullptr, &info, nullptr};
    };
    constexpr VkDescriptorType kStorage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kUniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    const VkWriteDescriptorSet writes[] = {
        image(scene_ds_, 0, shadow),
        buffer(scene_ds_, 1, kStorage, instances),
        buffer(scene_ds_, 2, kUniform, ubo_scene),
        buffer(scene_ds_, 3, kStorage, visible),
        buffer(cull_ds_, 0, kStorage, instances),
        buffer(cull_ds_, 1, kStorage, visible),
        buffer(cull_ds_, 2, kStorage, draws),
        buffer(cull_ds_, 3, kUniform, ubo_cull),
        buffer(cull_ds_, 4, kStorage, prototypes),
        image(post_ds_, 0, color),
        buffer(post_ds_, 1, kStorage, pixels),
        buffer(post_ds_, 2, kUniform, ubo_post),
        image(post_ds_, 3, depth),
    };
    vk_.vkUpdateDescriptorSets(d_.device, static_cast<uint32_t>(std::size(writes)), writes, 0, nullptr);
}

void NativeRenderer::render(const std::shared_ptr<const SceneMesh>& scene, const graph::EvalContext& ctx,
                            const Camera3D& cam, const Render3DOptions& opts, std::vector<uint8_t>* out_rgba8,
                            VkImage out_image, Render3DStats& stats) {
    std::string* err = &stats.error;
    const uint32_t W = opts.width, H = opts.height;
    const uint32_t S = std::clamp(opts.shadow_map_size, 512u, 4096u);
    if (W == 0 || H == 0 || std::max(W, H) > d_.properties.limits.maxImageDimension2D) {
        stats.error = "Image size " + std::to_string(W) + "x" + std::to_string(H) + " is not supported by this GPU";
        return;
    }
    if (!ensure_ready(*ctx.gpu, err) || !ensure_targets(W, H, S, err)) return;
    const VkDeviceSize pixel_bytes = static_cast<VkDeviceSize>(W) * H * 4u;
    if (out_rgba8 && !pixels_host_.buffer &&
        !create_buffer(pixel_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback, pixels_host_, err)) {
        return;
    }
    GpuScene* gpu = ensure_scene(*scene, &stats.cache_hit, err);
    if (!gpu) return;

    const uint32_t tod = std::min(opts.time_of_day, 2u);
    const float rain = std::clamp(opts.rain_wetness, 0.0f, 1.0f);
    const Vec3f eye = cam.eye_position();
    const Vec3f sun_dir = (tod == 1u) ? normalize({0.88f, 0.18f, 0.44f})
                        : ((tod == 2u) ? normalize({-0.55f, 0.52f, -0.65f}) : normalize({0.68f, 0.38f, 0.56f}));
    const Mat4 view = look_at(eye, cam.target, {0.0f, 1.0f, 0.0f});
    const Mat4 proj = perspective_vulkan(cam.fov_deg, static_cast<float>(W) / static_cast<float>(H), cam.near_plane, cam.far_plane);
    const Mat4 view_proj = mat4_mul(proj, view);

    const Bounds3f& bounds = scene->bounds;
    const Vec3f bcenter = bounds.valid ? (bounds.min_pt + bounds.max_pt) * 0.5f : cam.target;
    const Vec3f bext = bounds.valid ? (bounds.max_pt - bounds.min_pt) : Vec3f{200.0f, 100.0f, 200.0f};
    const float bradius = std::max(25.0f, std::sqrt(dot3(bext, bext)) * 0.56f);
    const auto light_vp = [&](const Vec3f& center, float rad) {
        const Mat4 lv = look_at(center + sun_dir * (bradius * 2.2f), center, {0.0f, 1.0f, 0.0f});
        return mat4_mul(ortho_vulkan(-rad, rad, -rad, rad, 1.0f, bradius * 4.8f), lv);
    };

    SceneUniforms su{};
    su.view_proj = view_proj;
    su.inv_view_proj = mat4_inverse(view_proj);
    su.light_view_proj0 = light_vp(cam.target, std::max(32.0f, bradius * 0.26f));
    su.light_view_proj1 = light_vp(cam.target, std::max(70.0f, bradius * 0.58f));
    su.light_view_proj = light_vp(bcenter, bradius * 1.02f);
    su.sun_and_mode[0] = sun_dir.x; su.sun_and_mode[1] = sun_dir.y; su.sun_and_mode[2] = sun_dir.z;
    su.sun_and_mode[3] = static_cast<float>(opts.mode);
    su.cam_and_fog[0] = eye.x; su.cam_and_fog[1] = eye.y; su.cam_and_fog[2] = eye.z;
    su.cam_and_fog[3] = std::max(140.0f, cam.distance * 2.5f);
    su.shadow_params[0] = stats.used_shadows ? 1.0f : 0.0f;
    su.shadow_params[1] = 0.0020f;
    su.shadow_params[2] = 1.0f / static_cast<float>(S);
    su.shadow_params[3] = (tod == 2u) ? 0.45f : 0.68f;
    su.env_params[0] = static_cast<float>(tod);
    su.env_params[1] = rain;
    su.env_params[2] = 1.0f;
    const float wind = std::clamp(opts.wind_strength, 0.0f, 4.0f);
    const float wind_yaw = opts.wind_direction_deg * 3.14159265f / 180.0f;
    su.wind[0] = std::cos(wind_yaw) * wind;
    su.wind[1] = std::sin(wind_yaw) * wind;
    su.wind[2] = opts.wind_time_s;
    std::memcpy(ubo_scene_.mapped, &su, sizeof(su));

    const uint32_t view_count = stats.used_shadows ? kViews : 1u;
    CullUniforms cu{};
    extract_frustum_planes(view_proj, cu.planes[0]);
    extract_frustum_planes(su.light_view_proj0, cu.planes[1]);
    extract_frustum_planes(su.light_view_proj1, cu.planes[2]);
    extract_frustum_planes(su.light_view_proj, cu.planes[3]);
    cu.cam_and_scale[0] = eye.x; cu.cam_and_scale[1] = eye.y; cu.cam_and_scale[2] = eye.z;
    cu.cam_and_scale[3] = 0.5f * static_cast<float>(H) / std::tan(cam.fov_deg * 3.14159265f / 360.0f);
    cu.total_instances = gpu->instance_count;
    cu.prototype_count = gpu->prototype_count;
    cu.view_count = view_count;
    cu.wind_reach = wind > 0.0f ? 0.5f : 0.0f;
    std::memcpy(ubo_cull_.mapped, &cu, sizeof(cu));

    PostUniforms pu{};
    pu.width = W;
    pu.height = H;
    pu.mode = opts.mode;
    pu.time_of_day = tod;
    pu.bloom_thresh = (tod == 2u) ? 0.85f : ((tod == 1u) ? 1.05f : 1.25f);
    pu.bloom_strength = (tod == 2u) ? 0.72f : ((tod == 1u) ? 0.42f : 0.26f);
    pu.exposure = (tod == 2u) ? 1.12f : ((tod == 1u) ? 1.05f : 1.00f);
    pu.rain_wetness = rain;
    pu.near_plane = cam.near_plane;
    pu.far_plane = cam.far_plane;
    std::memcpy(ubo_post_.mapped, &pu, sizeof(pu));
    for (const Buffer* b : {&ubo_scene_, &ubo_cull_, &ubo_post_}) vmaFlushAllocation(d_.allocator, b->allocation, 0, VK_WHOLE_SIZE);
    write_descriptors(*gpu);

    const VkDeviceSize draw_bytes = static_cast<VkDeviceSize>(gpu->prototype_count) * kMaxLods * kViews * sizeof(VkDrawIndexedIndirectCommand);
    const auto barrier = [&](VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags wrote, VkPipelineStageFlags to, VkAccessFlags reads) {
        const VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, wrote, reads};
        vk_.vkCmdPipelineBarrier(cmd, from, to, 0, 1, &mb, 0, nullptr, 0, nullptr);
    };
    const auto set_area = [&](VkCommandBuffer cmd, int32_t x, int32_t y, uint32_t w, uint32_t h) {
        const VkViewport vp{static_cast<float>(x), static_cast<float>(y), static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
        const VkRect2D sc{{x, y}, {w, h}};
        vk_.vkCmdSetViewport(cmd, 0, 1, &vp);
        vk_.vkCmdSetScissor(cmd, 0, 1, &sc);
    };
    const auto draw_scene = [&](VkCommandBuffer cmd, uint32_t view_index, VkPipeline static_pipe, VkPipeline instanced_pipe) {
        const VkDeviceSize zero = 0;
        DrawPush push{view_index > 0 ? view_index - 1u : 0u, 0u};
        if (gpu->index_count > 0) {
            vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, static_pipe);
            vk_.vkCmdPushConstants(cmd, scene_pl_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
            vk_.vkCmdBindVertexBuffers(cmd, 0, 1, &gpu->vertices.buffer, &zero);
            vk_.vkCmdBindIndexBuffer(cmd, gpu->indices.buffer, 0, VK_INDEX_TYPE_UINT32);
            vk_.vkCmdDrawIndexed(cmd, gpu->index_count, 1, 0, 0, 0);
        }
        if (gpu->instance_count == 0) return;
        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, instanced_pipe);
        vk_.vkCmdBindVertexBuffers(cmd, 0, 1, &gpu->proto_vertices.buffer, &zero);
        vk_.vkCmdBindIndexBuffer(cmd, gpu->proto_indices.buffer, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t p = 0; p < gpu->prototype_count; ++p) {
            const auto& proto = scene->prototypes[p];
            if (proto.instance_count == 0) continue;
            for (uint32_t lod = 0; lod < proto.lods.size(); ++lod) {
                push.first_visible = (view_index * kMaxLods + lod) * gpu->instance_count + proto.first_instance;
                vk_.vkCmdPushConstants(cmd, scene_pl_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
                const VkDeviceSize slot = (static_cast<VkDeviceSize>(view_index) * gpu->prototype_count + p) * kMaxLods + lod;
                vk_.vkCmdDrawIndexedIndirect(cmd, gpu->draws.buffer, slot * sizeof(VkDrawIndexedIndirectCommand), 1,
                                             sizeof(VkDrawIndexedIndirectCommand));
            }
        }
    };

    const bool rendered = d_.run_commands([&](VkCommandBuffer cmd) {
        if (gpu->instance_count > 0) {
            const VkBufferCopy reset{0, 0, draw_bytes};
            vk_.vkCmdCopyBuffer(cmd, gpu->draws_template.buffer, gpu->draws.buffer, 1, &reset);
            barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_);
            vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pl_, 0, 1, &cull_ds_, 0, nullptr);
            const uint32_t groups = (gpu->instance_count + kCullGroupSize - 1u) / kCullGroupSize;
            vk_.vkCmdDispatch(cmd, std::min(groups, kMaxGroups), (groups + kMaxGroups - 1u) / kMaxGroups, 1);
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
            vk_.vkCmdCopyBuffer(cmd, gpu->draws.buffer, gpu->draws_host.buffer, 1, &reset);
        }

        {
            // The atlas holds one cascade per quadrant.
            VkClearValue clear{};
            clear.depthStencil = {1.0f, 0};
            const VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, shadow_rp_, shadow_fb_, {{0, 0}, {S, S}}, 1, &clear};
            vk_.vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
            if (stats.used_shadows) {
                vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl_, 0, 1, &scene_ds_, 0, nullptr);
                const uint32_t half = S / 2u;
                const auto edge = static_cast<int32_t>(half);
                const int32_t corner[3][2] = {{0, 0}, {edge, 0}, {0, edge}};
                for (uint32_t c = 0; c < 3u; ++c) {
                    set_area(cmd, corner[c][0], corner[c][1], half, half);
                    draw_scene(cmd, c + 1u, shadow_static_, shadow_instanced_);
                }
            }
            vk_.vkCmdEndRenderPass(cmd);
        }

        {
            VkClearValue clears[2]{};
            clears[0].color = {{0.22f, 0.36f, 0.56f, 1.0f}};
            clears[1].depthStencil = {1.0f, 0};
            const VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, main_rp_, main_fb_, {{0, 0}, {W, H}}, 2, clears};
            vk_.vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
            vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl_, 0, 1, &scene_ds_, 0, nullptr);
            set_area(cmd, 0, 0, W, H);
            vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky_);
            vk_.vkCmdDraw(cmd, 3, 1, 0, 0);
            draw_scene(cmd, 0u, scene_static_, scene_instanced_);
            vk_.vkCmdEndRenderPass(cmd);
        }

        vk_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_);
        vk_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_pl_, 0, 1, &post_ds_, 0, nullptr);
        vk_.vkCmdDispatch(cmd, (W + 15u) / 16u, (H + 15u) / 16u, 1u);
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);

        if (out_rgba8) {
            const VkBufferCopy copy{0, 0, pixel_bytes};
            vk_.vkCmdCopyBuffer(cmd, pixels_.buffer, pixels_host_.buffer, 1, &copy);
        }
        if (out_image) {
            VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib.image = out_image;
            ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vk_.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {W, H, 1};
            vk_.vkCmdCopyBufferToImage(cmd, pixels_.buffer, out_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vk_.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                                     nullptr, 1, &ib);
        }
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    }, &stats.gpu_ms, err);
    if (!rendered) return;

    stats.vertices = scene->verts.size();
    stats.triangles = scene->inds.size() / 3u;
    if (gpu->instance_count > 0) {
        vmaInvalidateAllocation(d_.allocator, gpu->draws_host.allocation, 0, VK_WHOLE_SIZE);
        const auto* draws = static_cast<const VkDrawIndexedIndirectCommand*>(gpu->draws_host.mapped);
        const uint32_t slots = gpu->prototype_count * kMaxLods;
        for (uint32_t s = 0; s < slots; ++s) {
            stats.instances_visible += draws[s].instanceCount;
            stats.triangles += static_cast<std::size_t>(draws[s].instanceCount) * (draws[s].indexCount / 3u);
            stats.vertices += static_cast<std::size_t>(draws[s].instanceCount) * scene->prototypes[s / kMaxLods].verts.size();
            for (uint32_t v = 1; v < view_count; ++v) stats.instances_in_shadow_views += draws[v * slots + s].instanceCount;
        }
    }
    if (out_rgba8) {
        vmaInvalidateAllocation(d_.allocator, pixels_host_.allocation, 0, VK_WHOLE_SIZE);
        out_rgba8->resize(pixel_bytes);
        std::memcpy(out_rgba8->data(), pixels_host_.mapped, pixel_bytes);
    }
    stats.ok = true;
}

} // namespace

Render3DStats render_scene_native(const std::shared_ptr<const SceneMesh>& scene, const graph::EvalContext& ctx,
                                  const Camera3D& cam, const Render3DOptions& opts, std::vector<uint8_t>* out_rgba8,
                                  VkImage out_image) {
    Render3DStats stats;
    stats.width = opts.width;
    stats.height = opts.height;
    stats.backend_name = "SeedxelNativeVulkan";
    stats.used_camera = cam;
    stats.instances_submitted = scene->instances.size();
    stats.used_shadows = opts.enable_shadows && opts.mode == 0;
    stats.used_indirect_instancing = !scene->instances.empty();
    if (!ctx.gpu || !ctx.gpu->is_ready()) {
        stats.error = ctx.gpu && ctx.gpu->device_lost() ? "The Vulkan device was lost; initialise the GPU again"
                                                        : "Vulkan3DRenderer requires an active VulkanContext";
        return stats;
    }

    const std::shared_ptr<gpu::GpuDevice> device = ctx.gpu->shared_device();
    static std::mutex creation;
    std::shared_ptr<NativeRenderer> renderer;
    {
        constexpr const char* kKey = "viewport.native_renderer";
        std::lock_guard lock(creation);
        renderer = std::static_pointer_cast<NativeRenderer>(device->attachment(kKey));
        if (!renderer) {
            renderer = std::make_shared<NativeRenderer>(*device);
            device->set_attachment(kKey, renderer);
        }
    }
    std::lock_guard lock(renderer->mutex());
    renderer->render(scene, ctx, cam, opts, out_rgba8, out_image, stats);
    return stats;
}

} // namespace sx::viewport::detail
