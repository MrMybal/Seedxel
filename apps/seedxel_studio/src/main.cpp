#include "installation.hpp"
#include "sx/core/runtime.hpp"
#include "sx/core/image_io.hpp"
#include "sx/io/exchange.hpp"
#include "sx/mcp/live_link.hpp"
#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <cyui/Theme.h>
#include <cyui/modules/CodeEditor.h>
#include <cyui/modules/DataGrid.h>
#include <cyui/modules/FilePicker.h>
#include <cyui/modules/Nodes.h>
#include <cyui/modules/Plots.h>
#include <cyui/modules/Terminal.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Both the build and the portable bundle place Documentation next to bin.
std::string open_manual(bool french) {
    const char* base = SDL_GetBasePath();
    if (!base) return SDL_GetError();
    const std::filesystem::path bin(std::u8string(base, base + std::strlen(base)));
    const auto reader = (bin / ".." / "Documentation" / "Documentation.html").lexically_normal();
    std::error_code error;
    if (!std::filesystem::is_regular_file(reader, error)) return "Missing Documentation/Documentation.html";

    const auto path = reader.generic_u8string();
    std::string url = "file://";
    if (!path.starts_with(u8"/")) url += '/';
    constexpr char hex[] = "0123456789ABCDEF";
    for (unsigned char c : path) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '/' || c == ':' || c == '-' || c == '_' || c == '.' || c == '~') {
            url += static_cast<char>(c);
        } else {
            url += '%';
            url += hex[c >> 4];
            url += hex[c & 15];
        }
    }
    url += french ? "#/fr/studio/graph" : "#/en/studio/graph";
    if (!SDL_OpenURL(url.c_str())) return SDL_GetError();
    return "Opened Seedxel manual";
}

// Encodes (node_id, is_output, port_index) into a unique non-zero CyUI pin ItemId.
cyui::ItemId make_pin_id(sx::graph::NodeId node_id, bool is_output, uint32_t port) {
    return (static_cast<cyui::ItemId>(node_id) << 16) |
           (static_cast<cyui::ItemId>(is_output ? 1u : 0u) << 8) |
           static_cast<cyui::ItemId>(port + 1u);
}

bool decode_pin_id(cyui::ItemId pin_id, sx::graph::NodeId& node_id, bool& is_output, uint32_t& port) {
    if (pin_id < (1ull << 16)) return false;
    node_id = static_cast<sx::graph::NodeId>(pin_id >> 16);
    is_output = ((pin_id >> 8) & 0x1u) != 0u;
    const uint32_t raw_port = static_cast<uint32_t>(pin_id & 0xFFu);
    if (raw_port == 0) return false;
    port = raw_port - 1u;
    return true;
}

struct PreviewTexture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSet descriptor = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;

    void destroy(VkDevice device, VmaAllocator allocator) {
        if (descriptor != VK_NULL_HANDLE) {
            ImGui_ImplVulkan_RemoveTexture(descriptor);
            descriptor = VK_NULL_HANDLE;
        }
        if (sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device, sampler, nullptr);
            sampler = VK_NULL_HANDLE;
        }
        if (view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, view, nullptr);
            view = VK_NULL_HANDLE;
        }
        if (image != VK_NULL_HANDLE) {
            vmaDestroyImage(allocator, image, allocation);
            image = VK_NULL_HANDLE;
            allocation = nullptr;
        }
        width = 0;
        height = 0;
    }

    bool upload(const sx::gpu::VulkanContext& gpu,
                VkCommandPool cmd_pool,
                uint32_t w,
                uint32_t h,
                const uint8_t* rgba8) {
        if (!rgba8 || w == 0 || h == 0) return false;
        VkDevice dev = gpu.device();
        VmaAllocator alloc = gpu.allocator();
        vkDeviceWaitIdle(dev);
        destroy(dev, alloc);

        const VkDeviceSize size = static_cast<VkDeviceSize>(w) * h * 4u;

        VkBuffer staging = VK_NULL_HANDLE;
        VmaAllocation staging_alloc = nullptr;
        VmaAllocationInfo staging_info{};
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VmaAllocationCreateInfo saci{};
        saci.usage = VMA_MEMORY_USAGE_AUTO;
        saci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        if (vmaCreateBuffer(alloc, &bci, &saci, &staging, &staging_alloc, &staging_info) != VK_SUCCESS) {
            return false;
        }
        std::memcpy(staging_info.pMappedData, rgba8, static_cast<std::size_t>(size));

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VmaAllocationCreateInfo iaci{};
        iaci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (vmaCreateImage(alloc, &ici, &iaci, &image, &allocation, nullptr) != VK_SUCCESS) {
            vmaDestroyBuffer(alloc, staging, staging_alloc);
            return false;
        }

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vkAllocateCommandBuffers(dev, &cbai, &cmd);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);

        VkImageMemoryBarrier to_dst{};
        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = image;
        to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &to_dst);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cmd, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        VkImageMemoryBarrier to_read{};
        to_read.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_read.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read.image = image;
        to_read.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        to_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &to_read);

        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(gpu.graphics_queue(), 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(gpu.graphics_queue());

        vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd);
        vmaDestroyBuffer(alloc, staging, staging_alloc);

        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(dev, &ivci, nullptr, &view);

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        vkCreateSampler(dev, &sci, nullptr, &sampler);

        descriptor = ImGui_ImplVulkan_AddTexture(sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        width = w;
        height = h;
        return true;
    }
};

void check_vk_result(VkResult err) {
    if (err != VK_SUCCESS) {
        std::cerr << "[Seedxel Studio] Vulkan error: " << static_cast<int>(err) << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << '\n';
        return 1;
    }

    // Let the installation adapter finish its SDL subprocess work before SDL quits.
    struct SdlGuard { ~SdlGuard() { SDL_Quit(); } } sdl_guard;
    sx::studio::Installation installation(sx::runtime_root());
    if (!installation.startup()) {
        return 0;
    }
    std::string updated_from;
    bool request_update = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--cy-updated-from" && i + 1 < argc) updated_from = argv[++i];
        else if (arg == "--check-for-updates") request_update = true;
    }
    if (!installation.projects().empty()) {
        // Relative exports and graph files must survive repairs, updates and rollback.
        std::error_code ec;
        std::filesystem::current_path(installation.projects(), ec);
        if (ec) {
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Seedxel", ec.message().c_str(), nullptr);
            return 1;
        }
    }

    SDL_Window* window = SDL_CreateWindow(
        "Seedxel Studio — Procedural World Engine (Vulkan 1.3 + Slang + CyUI)",
        1520, 940,
        SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!window) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << '\n';
        return 1;
    }

    Uint32 ext_count = 0;
    const char* const* sdl_exts = SDL_Vulkan_GetInstanceExtensions(&ext_count);
    std::vector<const char*> inst_exts(sdl_exts, sdl_exts + ext_count);

    sx::mcp::Session session;
    std::string gpu_err;
    if (!session.init_gpu(inst_exts, true, &gpu_err)) {
        std::cerr << "Vulkan init failed: " << gpu_err << '\n';
        SDL_DestroyWindow(window);
        return 1;
    }
    session.create_demo_graph();

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!SDL_Vulkan_CreateSurface(window, session.gpu().instance(), nullptr, &surface)) {
        std::cerr << "SDL_Vulkan_CreateSurface failed: " << SDL_GetError() << '\n';
        SDL_DestroyWindow(window);
        return 1;
    }

    ImGui_ImplVulkanH_Window wd{};
    wd.Surface = surface;
    const VkFormat request_formats[] = {
        VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB,
    };
    wd.SurfaceFormat = ImGui_ImplVulkanH_SelectSurfaceFormat(
        session.gpu().physical_device(), wd.Surface, request_formats, 4, VK_COLORSPACE_SRGB_NONLINEAR_KHR);
    const VkPresentModeKHR present_modes[] = {VK_PRESENT_MODE_FIFO_KHR};
    wd.PresentMode = ImGui_ImplVulkanH_SelectPresentMode(
        session.gpu().physical_device(), wd.Surface, present_modes, 1);

    int fb_w = 0, fb_h = 0;
    SDL_GetWindowSizeInPixels(window, &fb_w, &fb_h);
    ImGui_ImplVulkanH_CreateOrResizeWindow(
        session.gpu().instance(), session.gpu().physical_device(), session.gpu().device(),
        &wd, session.gpu().graphics_queue_family(), nullptr, fb_w, fb_h, 2, 0);

    // Command pool for preview texture uploads
    VkCommandPool upload_pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo upci{};
    upci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    upci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    upci.queueFamilyIndex = session.gpu().graphics_queue_family();
    vkCreateCommandPool(session.gpu().device(), &upci, nullptr, &upload_pool);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    if (!installation.settings().empty()) io.IniFilename = installation.settings().c_str();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;

    cyui::apply(cyui::Config{});
    cyui::loadFonts(cyui::FontConfig{});

    ImGui_ImplSDL3_InitForVulkan(window);
    ImGui_ImplVulkan_InitInfo init_info{};
    init_info.ApiVersion = VK_API_VERSION_1_3;
    init_info.Instance = session.gpu().instance();
    init_info.PhysicalDevice = session.gpu().physical_device();
    init_info.Device = session.gpu().device();
    init_info.QueueFamily = session.gpu().graphics_queue_family();
    init_info.Queue = session.gpu().graphics_queue();
    init_info.DescriptorPoolSize = 32;
    init_info.MinImageCount = 2;
    init_info.ImageCount = wd.ImageCount;
    init_info.PipelineInfoMain.RenderPass = wd.RenderPass;
    init_info.PipelineInfoMain.Subpass = 0;
    init_info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    init_info.CheckVkResultFn = check_vk_result;
    ImGui_ImplVulkan_Init(&init_info);

    cyui::NodeState node_state;
    cyui::CodeEditor wrangle_editor;
    sx::graph::NodeId wrangle_loaded_node = 0;
    cyui::GridModel sheet_model(8, 5);
    cyui::GridState sheet_state;
    int sheet_tab = 0; // 0=Points, 1=Buildings, 2=Instances, 3=Navigation, 4=Micro-Details
    int last_sheet_tab = -1;
    uint64_t cook_revision = 0;
    uint64_t sheet_revision = 0;
    cyui::PlotState loss_plot_state;
    cyui::PlotState prof_plot_state;

    // Phase 10: Undo/Redo history, CyUI::FilePicker Save/Load .sxg, and Interactive Paint Brush Override
    sx::graph::GraphHistory history;
    history.reset(session.graph());
    auto saved_graph = session.graph().to_json();
    bool show_file_picker = false;
    bool file_picker_save_mode = false;
    cyui::FilePickerState fp_state;
    cyui::FileListing fp_listing;
    auto refresh_file_listing = [&](const std::string& dir) {
        fp_listing = {};
        fp_listing.directory = dir;
        std::error_code ec;
        cyui::ItemId fid = 1;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            cyui::FileEntry fe;
            fe.id = fid++;
            fe.name = entry.path().filename().string();
            fe.directory = entry.is_directory(ec);
            fe.bytes = fe.directory ? 0u : static_cast<std::uint64_t>(entry.file_size(ec));
            fp_listing.entries.push_back(std::move(fe));
        }
    };
    fp_state.directory = std::filesystem::current_path().generic_string();
    fp_state.pathText = fp_state.directory;
    fp_state.filename = "world.sxg";
    bool brush_paint_mode = false;
    float brush_radius = 0.08f;
    float brush_height_delta = 18.0f;

    // Phase 11: AI Copilot & MCP Terminal (CyUI::Terminal)
    cyui::Terminal copilot_term({100, 18}, 2000);
    cyui::TerminalViewState copilot_term_state;
    char copilot_input[512] = "";
    copilot_term.feed("\x1b[36mSeedxel AI Copilot & MCP Console ready.\x1b[0m Type 'help' or click a quick action.\r\n");

    sx::graph::CookReport last_cook;
    PreviewTexture preview_tex;
    bool needs_cook = true;
    bool needs_preview = true;
    uint32_t time_of_day_3d = 0; // 0=Day, 1=Golden Sunset, 2=Night City
    float rain_wetness_3d = 0.0f;
    int render_backend_3d = 0;   // 0=Auto (Cyveyl), 1=Native Vulkan, 2=Cyveyl 2.4
    int cyveyl_mode_3d = 0;      // 0=RasterPure, 1=RasterForward, 2=Hybrid RT, 3=PathTrace RT, 4=PathTrace Offline
    bool rebuild_swapchain = false;
    bool view_3d = true;
    bool enable_shadows_3d = true;
    uint32_t viz_mode = 0; // In 3D: 0=Lit,1=Normal,2=Depth; in 2D: 0=Shaded,1=Height,2=Slope,3=Flow,4=Curvature
    sx::viewport::Camera3D camera3d;
    bool camera_auto_frame = true;
    std::string status_message = "Ready";

    auto run_copilot = [&](const std::string& cmd) {
        if (cmd.empty()) return;
        copilot_term.feed("\x1b[33m> " + cmd + "\x1b[0m\r\n");
        bool changed = false;
        std::string reply = session.execute_copilot_command(cmd, &changed);
        std::string vt_reply;
        for (char c : reply) {
            if (c == '\n') vt_reply += "\r\n";
            else vt_reply += c;
        }
        copilot_term.feed(vt_reply + "\r\n");
        if (changed) {
            camera_auto_frame = true;
            needs_cook = true;
        }
    };

    auto rebuild_spreadsheet = [&]() {
        std::vector<std::string> headers;
        std::vector<std::vector<std::string>> rows;
        constexpr std::size_t kMaxRows = 250;

        if (sheet_tab == 0 && last_cook.output.points && last_cook.output.points->count() > 0) {
            headers = {"id", "P.x", "P.y", "P.z", "pscale"};
            const auto& pts = *last_cook.output.points;
            const std::size_t n = std::min(kMaxRows, pts.count());
            for (std::size_t i = 0; i < n; ++i) {
                const auto& p = (*pts.positions)[i];
                const float sc = (pts.pscale && i < pts.pscale->size()) ? (*pts.pscale)[i] : 1.0f;
                const uint32_t id = (pts.ids && i < pts.ids->size()) ? (*pts.ids)[i] : static_cast<uint32_t>(i);
                rows.push_back({std::to_string(id), std::to_string(p.x), std::to_string(p.y), std::to_string(p.z), std::to_string(sc)});
            }
        } else if (sheet_tab == 1 && last_cook.output.city && !last_cook.output.city->empty()) {
            headers = {"bldg_id", "zone", "floors", "width_m", "depth_m", "rooms"};
            const auto& bldgs = last_cook.output.city->buildings;
            const std::size_t n = std::min(kMaxRows, bldgs.size());
            for (std::size_t i = 0; i < n; ++i) {
                const auto& b = bldgs[i];
                const char* zn = (b.zone == sx::BuildingZone::Downtown) ? "Downtown"
                               : (b.zone == sx::BuildingZone::Commercial ? "Commercial" : "Residential");
                std::size_t rcnt = 0;
                for (const auto& fp : b.floorplans) rcnt += fp.rooms.size();
                rows.push_back({std::to_string(b.id), zn, std::to_string(b.floors),
                                std::to_string(b.width_m), std::to_string(b.depth_m), std::to_string(rcnt)});
            }
        } else if (sheet_tab == 2 && last_cook.output.instances && !last_cook.output.instances->empty()) {
            headers = {"idx", "prototype", "P.x", "P.y", "P.z", "scale"};
            const auto& inst = *last_cook.output.instances;
            const std::size_t n = std::min(kMaxRows, inst.count());
            for (std::size_t i = 0; i < n; ++i) {
                const uint32_t pid = inst.prototype_ids[i];
                const std::string pname = pid < inst.prototypes.size() ? inst.prototypes[pid].name : std::to_string(pid);
                const auto& p = inst.positions[i];
                rows.push_back({std::to_string(i), pname, std::to_string(p.x), std::to_string(p.y),
                                std::to_string(p.z), std::to_string(inst.scales[i])});
            }
        } else if (sheet_tab == 3 && last_cook.output.navigation && !last_cook.output.navigation->empty()) {
            headers = {"wp_id", "agent_mask", "P.x", "P.y", "P.z", "building"};
            const auto& wps = last_cook.output.navigation->waypoints;
            const std::size_t n = std::min(kMaxRows, wps.size());
            for (std::size_t i = 0; i < n; ++i) {
                const auto& w = wps[i];
                rows.push_back({std::to_string(w.id), std::to_string(static_cast<int>(w.agent_mask)),
                                std::to_string(w.position.x), std::to_string(w.position.y),
                                std::to_string(w.position.z), std::to_string(w.building_id)});
            }
        } else if (sheet_tab == 4 && last_cook.output.micro_details && !last_cook.output.micro_details->empty()) {
            headers = {"idx", "kind", "P.x", "P.y", "P.z", "size_cm"};
            const auto& md = *last_cook.output.micro_details;
            const std::size_t n = std::min(kMaxRows, md.count());
            for (std::size_t i = 0; i < n; ++i) {
                const auto& p = md.positions[i];
                rows.push_back({std::to_string(i), std::to_string(static_cast<int>(md.kinds[i])),
                                std::to_string(p.x), std::to_string(p.y),
                                std::to_string(p.z), std::to_string(md.scales_cm[i])});
            }
        } else {
            headers = {"status"};
            rows = {{"No elements in selected attribute domain"}};
        }

        const std::size_t cols = headers.size();
        const std::size_t total_rows = rows.size() + 1;
        std::vector<cyui::GridCell> cells(total_rows * cols);
        for (std::size_t c = 0; c < cols; ++c) {
            cells[c].text = headers[c];
            cells[c].style = 1; // bold header
            cells[c].literal = true;
        }
        for (std::size_t r = 0; r < rows.size(); ++r) {
            for (std::size_t c = 0; c < cols && c < rows[r].size(); ++c) {
                cells[(r + 1) * cols + c].text = rows[r][c];
                cells[(r + 1) * cols + c].literal = true;
            }
        }
        sheet_model.assign(total_rows, cols, cells);
        sheet_revision = cook_revision;
        last_sheet_tab = sheet_tab;
    };

    auto upload_preview = [&]() {
        if (view_3d) {
            sx::viewport::Render3DOptions ropts;
            ropts.width = 768;
            ropts.height = 576;
            ropts.mode = std::min(viz_mode, 2u);
            ropts.enable_shadows = enable_shadows_3d;
            ropts.time_of_day = time_of_day_3d;
            ropts.rain_wetness = rain_wetness_3d;
            ropts.backend = static_cast<sx::viewport::RenderBackend>(render_backend_3d);
            ropts.cyveyl_mode = static_cast<sx::viewport::CyveylMode>(cyveyl_mode_3d);
            ropts.auto_frame = camera_auto_frame;
            ropts.camera = camera3d;
            std::vector<uint8_t> rgba;
            const auto st = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(
                last_cook.output, session.eval_context(), ropts, rgba);
            if (st.ok) {
                camera3d = st.used_camera;
                camera_auto_frame = false;
                preview_tex.upload(session.gpu(), upload_pool, st.width, st.height, rgba.data());
                status_message = "Cook " + std::to_string(last_cook.total_ms) + " ms | " +
                                 (st.used_cyveyl ? ("Cyveyl 2.4 [" + st.cyveyl_mode_name +
                                                    (st.cache_hit ? " CACHED" : "") + " " +
                                                    std::to_string(static_cast<int>(st.gpu_ms)) + "ms] ")
                                                 : "Vulkan ") +
                                 std::to_string(st.triangles) + " tris | Inst " +
                                 std::to_string(st.instances_visible) + "/" + std::to_string(st.instances_submitted) +
                                 (st.used_shadows ? " | PCF Shadows" : "") + " (" + std::to_string(st.gpu_ms) + " ms)";
            }
        } else {
            uint32_t pw = 0, ph = 0;
            std::vector<uint8_t> rgba;
            bool used_gpu = false;
            double gpu_ms = 0.0;
            std::string err;
            if (sx::graph::render_geometry_preview_rgba8(
                    last_cook.output, session.eval_context(), pw, ph, rgba, &used_gpu, &gpu_ms, &err, viz_mode)) {
                preview_tex.upload(session.gpu(), upload_pool, pw, ph, rgba.data());
                status_message = "Cook " + std::to_string(last_cook.total_ms) + " ms | 2D Preview (" +
                                 (used_gpu ? "GPU" : "CPU") + ") " + std::to_string(gpu_ms) + " ms";
            }
        }
        needs_preview = false;
    };

    sx::mcp::LiveLinkServer live_link;
    int tool_3d_mode = 0; // 0=Orbit, 1=Paint Park, 2=Paint Downtown, 3=Paint Water, 4=Sculpt Raise, 5=Draw Road Spline
    float tool_3d_radius = 45.0f;

    auto recook_and_upload = [&]() {
        last_cook = session.cook();
        ++cook_revision;
        if (!last_cook.ok) {
            status_message = "Cook error: " + last_cook.error;
            needs_cook = false;
            return;
        }
        needs_cook = false;
        upload_preview();
        if (live_link.is_running() && live_link.client_count() > 0) {
            const std::string live_glb = "seedxel_livelink_live.glb";
            std::size_t gv = 0, gt = 0;
            if (sx::viewport::Vulkan3DRenderer::export_scene_glb(
                    last_cook.output, session.eval_context(), live_glb, 2u, &gv, &gt)) {
                sx::mcp::LiveLinkSceneUpdate upd;
                upd.revision = cook_revision;
                upd.scene_name = "SeedxelStudioLive";
                upd.glb_path = std::filesystem::absolute(live_glb).string();
                upd.buildings = last_cook.output.city ? last_cook.output.city->buildings.size() : 0u;
                upd.triangles = gt;
                upd.instances = last_cook.output.instances ? last_cook.output.instances->count() : 0u;
                live_link.broadcast_scene_update(upd);
            }
        }
    };

    bool running = true;
    while (running) {
        installation.poll();
        bool close_requested = false;
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL3_ProcessEvent(&ev);
            if (ev.type == SDL_EVENT_QUIT) close_requested = true;
            if (ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
                ev.window.windowID == SDL_GetWindowID(window)) {
                close_requested = true;
            }
        }
        if (close_requested) {
            if (installation.projects().empty()) break;
            const auto graph = session.graph().to_json();
            std::string draft;
            if (auto* node = session.graph().find_node(wrangle_loaded_node)) {
                const auto code = node->params.find("code");
                if (code != node->params.end() && std::holds_alternative<std::string>(code->second) &&
                    std::get<std::string>(code->second) != wrangle_editor.text())
                    draft = wrangle_editor.text();
            }
            if ((graph == saved_graph && draft.empty()) || installation.save_recovery(graph.dump(2), draft)) break;
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Seedxel", installation.message().c_str(), window);
        }

        if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) {
            SDL_Delay(16);
            continue;
        }

        int cur_w = 0, cur_h = 0;
        SDL_GetWindowSizeInPixels(window, &cur_w, &cur_h);
        if (cur_w > 0 && cur_h > 0 && (rebuild_swapchain || wd.Width != cur_w || wd.Height != cur_h)) {
            ImGui_ImplVulkan_SetMinImageCount(2);
            ImGui_ImplVulkanH_CreateOrResizeWindow(
                session.gpu().instance(), session.gpu().physical_device(), session.gpu().device(),
                &wd, session.gpu().graphics_queue_family(), nullptr, cur_w, cur_h, 2, 0);
            wd.FrameIndex = 0;
            rebuild_swapchain = false;
        }

        if (needs_cook) {
            history.push(session.graph());
            recook_and_upload();
        } else if (needs_preview) {
            upload_preview();
        }
        if (live_link.is_running()) {
            live_link.poll(&session);
        }

        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        // Global Ctrl+Z / Ctrl+Y Undo/Redo shortcuts
        if (ImGui::GetIO().KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Z, false) && history.can_undo()) {
            std::string uerr;
            if (history.undo(session.graph(), session.registry(), &uerr)) {
                recook_and_upload();
                status_message = "Undo (" + std::to_string(history.cursor() + 1) + "/" + std::to_string(history.size()) + ")";
            }
        }
        if (ImGui::GetIO().KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Y, false) && history.can_redo()) {
            std::string rerr;
            if (history.redo(session.graph(), session.registry(), &rerr)) {
                recook_and_upload();
                status_message = "Redo (" + std::to_string(history.cursor() + 1) + "/" + std::to_string(history.size()) + ")";
            }
        }

        ImGui::DockSpaceOverViewport(0, ImGui::GetMainViewport());

        if (ImGui::IsKeyPressed(ImGuiKey_F1, false)) status_message = open_manual(false);
        if (ImGui::BeginMainMenuBar()) {
            if (ImGui::BeginMenu("File")) {
                if (ImGui::MenuItem("Open Graph (.sxg)...")) {
                    file_picker_save_mode = false;
                    show_file_picker = true;
                    refresh_file_listing(fp_state.directory);
                }
                if (ImGui::MenuItem("Save Graph (.sxg)...")) {
                    file_picker_save_mode = true;
                    show_file_picker = true;
                    refresh_file_listing(fp_state.directory);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Undo", "Ctrl+Z", false, history.can_undo())) {
                    if (history.undo(session.graph(), session.registry())) recook_and_upload();
                }
                if (ImGui::MenuItem("Redo", "Ctrl+Y", false, history.can_redo())) {
                    if (history.redo(session.graph(), session.registry())) recook_and_upload();
                }
                ImGui::EndMenu();
            }
            if (ImGui::BeginMenu("Graph")) {
                if (ImGui::MenuItem("Load Unified World Showcase (Terrain + Rivers + City CGA + Forest)")) {
                    session.create_unified_world_demo_graph();
                    view_3d = true;
                    camera_auto_frame = true;
                    needs_cook = true;
                }
                if (ImGui::MenuItem("Load Hydrology + Winter Biome Demo (Rivers, Lakes & Snow)")) {
                    session.graph() = sx::graph::Graph{};
                    const auto n_t = session.graph().add_node("terrain.generate_gpu", session.registry(), "AlpineRange", 40.0f, 120.0f);
                    const auto n_e = session.graph().add_node("terrain.erode_gpu", session.registry(), "ErosionGPU", 260.0f, 120.0f);
                    const auto n_w = session.graph().add_node("water.hydrology_rivers_lakes", session.registry(), "RiversAndLakes", 480.0f, 120.0f);
                    const auto n_b = session.graph().add_node("biome.climate_seasons", session.registry(), "WinterBiome", 700.0f, 120.0f);
                    session.graph().connect(n_t, 0, n_e, 0);
                    session.graph().connect(n_e, 0, n_w, 0);
                    session.graph().connect(n_w, 0, n_b, 0);
                    session.graph().set_output_node(n_b);
                    camera_auto_frame = true;
                    needs_cook = true;
                }
                if (ImGui::MenuItem("Load Full City A-to-Z Demo (km -> cm)")) {
                    session.create_city_demo_graph();
                    camera_auto_frame = true;
                    needs_cook = true;
                }
                if (ImGui::MenuItem("Load 3D SDF Cliff Arch & Cave Demo")) {
                    session.create_sdf_demo_graph();
                    view_3d = true;
                    camera_auto_frame = true;
                    needs_cook = true;
                }
                if (ImGui::MenuItem("Load Macro World Demo (Terrain + Roads + Foliage)")) {
                    session.create_world_demo_graph();
                    camera_auto_frame = true;
                    needs_cook = true;
                }
                if (ImGui::MenuItem("Reset Terrain Demo Graph")) {
                    session.create_demo_graph();
                    camera_auto_frame = true;
                    needs_cook = true;
                }
                if (ImGui::BeginMenu("Add Node")) {
                    for (const auto* def : session.registry().list()) {
                        if (ImGui::MenuItem(def->type.c_str())) {
                            session.graph().add_node(def->type, session.registry(), {}, 200.0f, 220.0f);
                            needs_cook = true;
                        }
                    }
                    ImGui::EndMenu();
                }
                if (ImGui::MenuItem("Cook Now")) {
                    needs_cook = true;
                }
                if (ImGui::MenuItem("Export Preview PNG (seedxel_studio_preview.png)")) {
                    uint32_t pw = 0, ph = 0;
                    std::vector<uint8_t> rgba;
                    std::string err;
                    if (sx::graph::render_geometry_preview_rgba8(
                            last_cook.output, session.eval_context(), pw, ph, rgba, nullptr, nullptr, &err, viz_mode) &&
                        sx::write_png_rgba8("seedxel_studio_preview.png", pw, ph, rgba.data(), &err)) {
                        status_message = "Saved seedxel_studio_preview.png";
                    } else {
                        status_message = "Export failed: " + err;
                    }
                }
                if (ImGui::MenuItem("Export EXR 32-bit (Shaderixel -> seedxel_height.exr)")) {
                    std::string err;
                    if (last_cook.output.heightfield) {
                        auto col = sx::graph::resolve_heightfield_cpu(*last_cook.output.heightfield, "height", session.eval_context(), nullptr, &err);
                        if (col && sx::io::write_exr_f32("seedxel_height.exr", last_cook.output.heightfield->width, last_cook.output.heightfield->height, col->data(), &err)) {
                            status_message = "Saved seedxel_height.exr (32-bit float for Shaderixel)";
                        } else {
                            status_message = "EXR export failed: " + err;
                        }
                    }
                }
                if (ImGui::MenuItem("Export GLB 2.0 (MeshShade -> seedxel_terrain.glb)")) {
                    std::string err;
                    if (last_cook.output.heightfield) {
                        auto col = sx::graph::resolve_heightfield_cpu(*last_cook.output.heightfield, "height", session.eval_context(), nullptr, &err);
                        auto mesh = col ? sx::io::heightfield_to_polymesh(*last_cook.output.heightfield, *col, 2) : nullptr;
                        if (mesh && sx::io::write_mesh_glb("seedxel_terrain.glb", *mesh, &err)) {
                            status_message = "Saved seedxel_terrain.glb (" + std::to_string(mesh->triangle_count()) + " tris for MeshShade)";
                        } else {
                            status_message = "GLB export failed: " + err;
                        }
                    }
                }
                ImGui::EndMenu();
            }
            if (ImGui::BeginMenu("Help")) {
                if (ImGui::MenuItem("Check for updates...", nullptr, false,
                                    installation.managed() && !installation.busy())) installation.open_updates();
                if (installation.managed()) {
                    bool automatic = installation.automatic();
                    if (ImGui::MenuItem("Check automatically at startup", nullptr, &automatic))
                        installation.set_automatic(automatic);
                } else {
                    ImGui::TextDisabled("Updates require a CyInstaller installation or portable bundle.");
                }
                if (!updated_from.empty()) ImGui::Text("Updated from %s", updated_from.c_str());
                if (!installation.message().empty()) ImGui::TextWrapped("%s", installation.message().c_str());
                ImGui::Separator();
                if (ImGui::MenuItem("Studio manual", "F1")) status_message = open_manual(false);
                if (ImGui::MenuItem("Manuel du Studio (FR)")) status_message = open_manual(true);
                ImGui::EndMenu();
            }
            ImGui::Separator();
            if (!installation.message().empty()) ImGui::TextUnformatted(installation.message().c_str());
            ImGui::Text("GPU: %s | %s", session.gpu().info().device_name.c_str(), status_message.c_str());
            ImGui::EndMainMenuBar();
        }

        // 1. Node Graph Panel (CyUI::Nodes)
        if (ImGui::Begin("Procedural Graph")) {
            std::vector<cyui::Node> ui_nodes;
            std::vector<cyui::NodeLink> ui_links;
            for (const auto& [id, n] : session.graph().nodes()) {
                const auto* def = session.registry().find(n.type);
                cyui::Node un;
                un.id = static_cast<cyui::ItemId>(id);
                un.position = {n.pos_x, n.pos_y};
                un.label = n.name + " [" + n.type + "]";
                un.colorIndex = (id == session.graph().output_node()) ? 2 : 0;
                if (def) {
                    for (uint32_t i = 0; i < def->input_count; ++i) {
                        un.inputs.push_back({make_pin_id(id, false, i), "in" + std::to_string(i), 1});
                    }
                    for (uint32_t o = 0; o < def->output_count; ++o) {
                        un.outputs.push_back({make_pin_id(id, true, o), "out" + std::to_string(o), 2});
                    }
                }
                ui_nodes.push_back(std::move(un));
            }
            cyui::ItemId link_id = 1;
            for (const auto& l : session.graph().links()) {
                ui_links.push_back({
                    link_id++,
                    make_pin_id(l.from_node, true, l.from_port),
                    make_pin_id(l.to_node, false, l.to_port),
                    2,
                });
            }

            if (ImGui::Button("Auto Layout")) {
                const auto moves = cyui::arrangeNodes(ui_nodes, ui_links);
                for (const auto& m : moves) {
                    if (auto* n = session.graph().find_node(static_cast<sx::graph::NodeId>(m.id))) {
                        n->pos_x = static_cast<float>(m.position.x);
                        n->pos_y = static_cast<float>(m.position.y);
                    }
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Recook")) {
                needs_cook = true;
            }

            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const auto res = cyui::nodeEditor("seedxel_graph", node_state, ui_nodes, ui_links, avail);
            if (res.moved.committed()) {
                for (const auto& m : res.moved.value) {
                    if (auto* n = session.graph().find_node(static_cast<sx::graph::NodeId>(m.id))) {
                        n->pos_x = static_cast<float>(m.position.x);
                        n->pos_y = static_cast<float>(m.position.y);
                    }
                }
            }
            if (res.connect) {
                sx::graph::NodeId fn = 0, tn = 0;
                bool fo = false, to = false;
                uint32_t fp = 0, tp = 0;
                if (decode_pin_id(res.connectFrom, fn, fo, fp) && decode_pin_id(res.connectTo, tn, to, tp)) {
                    if (!fo && to) {
                        std::swap(fn, tn);
                        std::swap(fp, tp);
                    }
                    std::string cerr;
                    if (session.graph().connect(fn, fp, tn, tp, &cerr)) {
                        needs_cook = true;
                    } else {
                        status_message = cerr;
                    }
                }
            }
            for (auto del_id : res.removeNodes) {
                session.graph().remove_node(static_cast<sx::graph::NodeId>(del_id));
                needs_cook = true;
            }
        }
        ImGui::End();

        // 2. Viewport / Preview Panel (Interactive 3D Vulkan Orbit/Zoom + 2D Layer Map)
        if (ImGui::Begin("Viewport Preview (Vulkan + Slang)")) {
            if (ImGui::Checkbox("3D Perspective", &view_3d)) {
                viz_mode = 0;
                camera_auto_frame = true;
                needs_preview = true;
            }
            ImGui::SameLine();
            if (view_3d) {
                static const char* k3DLabels[] = {"3D Lit", "3D Normals", "3D Depth"};
                int m = static_cast<int>(std::min(viz_mode, 2u));
                ImGui::SetNextItemWidth(130.0f);
                if (ImGui::Combo("Mode", &m, k3DLabels, 3)) {
                    viz_mode = static_cast<uint32_t>(m);
                    needs_preview = true;
                }
                ImGui::SameLine();
                static const char* kBackendLabels[] = {"Auto(Cyveyl)", "NativeVK", "Cyveyl 2.4"};
                ImGui::SetNextItemWidth(112.0f);
                if (ImGui::Combo("Engine", &render_backend_3d, kBackendLabels, 3)) {
                    needs_preview = true;
                }
                if (sx::viewport::Vulkan3DRenderer::is_cyveyl_available() && render_backend_3d != 1) {
                    ImGui::SameLine();
                    static const char* kCyModes[] = {"RasterPure", "Forward+", "Hybrid RT", "PT Realtime", "PT Offline"};
                    ImGui::SetNextItemWidth(108.0f);
                    if (ImGui::Combo("CyMode", &cyveyl_mode_3d, kCyModes, 5)) {
                        needs_preview = true;
                    }
                }
                ImGui::SameLine();
                static const char* kTodLabels[] = {"Day", "Sunset", "Night"};
                int tod_i = static_cast<int>(std::min(time_of_day_3d, 2u));
                ImGui::SetNextItemWidth(92.0f);
                if (ImGui::Combo("Sky", &tod_i, kTodLabels, 3)) {
                    time_of_day_3d = static_cast<uint32_t>(tod_i);
                    needs_preview = true;
                }
                ImGui::SameLine();
                ImGui::SetNextItemWidth(80.0f);
                if (ImGui::SliderFloat("Rain", &rain_wetness_3d, 0.0f, 1.0f, "%.2f")) {
                    needs_preview = true;
                }
                ImGui::SameLine();
                if (ImGui::Checkbox("PCF Shadows", &enable_shadows_3d)) {
                    needs_preview = true;
                }
                ImGui::SameLine();
                if (ImGui::Button("Export GLB")) {
                    std::size_t gv = 0, gt = 0;
                    std::string gerr;
                    if (sx::viewport::Vulkan3DRenderer::export_scene_glb(
                            last_cook.output, session.eval_context(), "seedxel_studio_scene.glb", 2u, &gv, &gt, &gerr)) {
                        status_message = "Exported AAA 3D Scene -> seedxel_studio_scene.glb (" + std::to_string(gt) + " tris)";
                    } else {
                        status_message = "GLB export failed: " + gerr;
                    }
                }
                ImGui::SameLine();
                static const char* k3DTools[] = {"Orbit", "Paint Park", "Paint Downtown", "Paint Water", "Sculpt Raise", "Draw Road"};
                ImGui::SetNextItemWidth(122.0f);
                ImGui::Combo("Tool", &tool_3d_mode, k3DTools, 6);
                ImGui::SameLine();
                if (ImGui::Button(live_link.is_running() ? "Live-Link: ON" : "Live-Link UE5")) {
                    if (live_link.is_running()) {
                        live_link.stop();
                        status_message = "UE5 Live-Link server stopped";
                    } else {
                        std::string lerr;
                        if (live_link.start(47821, &lerr)) {
                            status_message = "UE5 Live-Link listening on 127.0.0.1:47821";
                        } else {
                            status_message = "Live-Link error: " + lerr;
                        }
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Reset Cam")) {
                    camera3d.yaw_rad = 0.65f;
                    camera3d.pitch_rad = 0.48f;
                    camera_auto_frame = true;
                    needs_preview = true;
                }
                ImGui::SameLine();
                ImGui::TextDisabled(tool_3d_mode == 0 ? "(Right-drag: orbit, Scroll: zoom)" : "(Left-click 3D terrain to edit!)");
            } else {
                static const char* kVizLabels[] = {"Shaded", "Height", "Slope", "Flow", "Curvature"};
                int cur_viz = static_cast<int>(viz_mode);
                ImGui::SetNextItemWidth(160.0f);
                if (ImGui::Combo("Layer View", &cur_viz, kVizLabels, 5)) {
                    viz_mode = static_cast<uint32_t>(cur_viz);
                    needs_preview = true;
                }
                ImGui::SameLine();
                ImGui::Checkbox("Artist Sculpt Brush", &brush_paint_mode);
                if (brush_paint_mode) {
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(90.0f);
                    ImGui::DragFloat("Radius", &brush_radius, 0.005f, 0.01f, 0.35f);
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(90.0f);
                    ImGui::DragFloat("Height +m", &brush_height_delta, 1.0f, -60.0f, 80.0f);
                }
            }
            ImGui::Separator();
            if (preview_tex.descriptor != VK_NULL_HANDLE) {
                const ImVec2 avail = ImGui::GetContentRegionAvail();
                const float aspect = preview_tex.height > 0 ? static_cast<float>(preview_tex.width) / static_cast<float>(preview_tex.height) : 1.0f;
                float draw_w = std::max(64.0f, avail.x);
                float draw_h = draw_w / aspect;
                if (draw_h > avail.y) {
                    draw_h = std::max(64.0f, avail.y);
                    draw_w = draw_h * aspect;
                }
                const ImVec2 img_min = ImGui::GetCursorScreenPos();
                ImGui::Image(reinterpret_cast<ImTextureID>(preview_tex.descriptor), ImVec2(draw_w, draw_h));
                if (!view_3d && brush_paint_mode && ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    const ImVec2 mp = ImGui::GetIO().MousePos;
                    const float u = std::clamp((mp.x - img_min.x) / std::max(1.0f, draw_w), 0.0f, 1.0f);
                    const float v = std::clamp((mp.y - img_min.y) / std::max(1.0f, draw_h), 0.0f, 1.0f);
                    // Append non-destructive brush stroke to output override.paint_mask node (creating one if needed)
                    auto out_id = session.graph().output_node();
                    auto* onode = session.graph().find_node(out_id);
                    if (!onode || onode->type != "override.paint_mask") {
                        const auto np = session.graph().add_node("override.paint_mask", session.registry(), "ArtistSculpt", 1040.0f, 120.0f);
                        if (out_id != 0) session.graph().connect(out_id, 0, np, 0);
                        session.graph().set_output_node(np);
                        onode = session.graph().find_node(np);
                    }
                    if (onode) {
                        nlohmann::json arr = nlohmann::json::array();
                        try { arr = nlohmann::json::parse(sx::graph::param_str(*onode, "strokes_json", "[]")); } catch (...) {}
                        if (!arr.is_array()) arr = nlohmann::json::array();
                        arr.push_back({{"u", u}, {"v", v}, {"radius", brush_radius}, {"value", 1.0f}, {"height_delta", brush_height_delta}});
                        session.graph().set_param(onode->id, "strokes_json", arr.dump());
                        needs_cook = true;
                    }
                }
                if (view_3d && ImGui::IsItemHovered()) {
                    if (tool_3d_mode > 0 && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && last_cook.output.heightfield) {
                        // Interactive 3D Viewport Raycast onto terrain horizontal plane!
                        const ImVec2 mp = ImGui::GetIO().MousePos;
                        const float ndc_x = ((mp.x - img_min.x) / std::max(1.0f, draw_w)) * 2.0f - 1.0f;
                        const float ndc_y = 1.0f - ((mp.y - img_min.y) / std::max(1.0f, draw_h)) * 2.0f;
                        const float cy = std::cos(camera3d.yaw_rad), sy = std::sin(camera3d.yaw_rad);
                        const float cp = std::cos(camera3d.pitch_rad), sp = std::sin(camera3d.pitch_rad);
                        const sx::Vec3f eye{
                            camera3d.target.x + camera3d.distance * cp * sy,
                            camera3d.target.y + camera3d.distance * sp,
                            camera3d.target.z + camera3d.distance * cp * cy,
                        };
                        const sx::Vec3f fwd = sx::normalize(camera3d.target - eye);
                        const sx::Vec3f right = sx::normalize({-fwd.z, 0.0f, fwd.x});
                        const sx::Vec3f up{
                            right.y * fwd.z - right.z * fwd.y,
                            right.z * fwd.x - right.x * fwd.z,
                            right.x * fwd.y - right.y * fwd.x,
                        };
                        const float tan_half = std::tan(camera3d.fov_deg * 0.5f * 3.14159265f / 180.0f);
                        const sx::Vec3f ray = sx::normalize(fwd + right * (ndc_x * aspect * tan_half) + up * (ndc_y * tan_half));
                        if (std::abs(ray.y) > 1e-4f) {
                            const float t_hit = (camera3d.target.y - eye.y) / ray.y;
                            if (t_hit > 0.0f) {
                                const auto& hf = *last_cook.output.heightfield;
                                const float wx = std::clamp(eye.x + ray.x * t_hit, 12.0f, hf.world_size_x - 12.0f);
                                const float wz = std::clamp(eye.z + ray.z * t_hit, 12.0f, hf.world_size_z - 12.0f);
                                const auto out_id = session.graph().output_node();
                                auto* onode = session.graph().find_node(out_id);
                                if (tool_3d_mode == 5) {
                                    if (!onode || onode->type != "edit.draw_road_spline") {
                                        const auto ns = session.graph().add_node("edit.draw_road_spline", session.registry(), "UserRoadSpline", 1120.0f, 120.0f);
                                        if (out_id != 0) session.graph().connect(out_id, 0, ns, 0);
                                        session.graph().set_output_node(ns);
                                        onode = session.graph().find_node(ns);
                                    }
                                    if (onode) {
                                        nlohmann::json pts = nlohmann::json::array();
                                        try { pts = nlohmann::json::parse(sx::graph::param_str(*onode, "points_json", "[]")); } catch (...) {}
                                        pts.push_back({{"x", wx}, {"z", wz}});
                                        session.graph().set_param(onode->id, "points_json", pts.dump());
                                        needs_cook = true;
                                    }
                                } else {
                                    static const char* kZoneNames[] = {"", "Park", "Downtown", "Water", "Raise"};
                                    if (!onode || onode->type != "edit.paint_zone_mask") {
                                        const auto np = session.graph().add_node("edit.paint_zone_mask", session.registry(), "ZoneBrushEdit", 1120.0f, 120.0f);
                                        if (out_id != 0) session.graph().connect(out_id, 0, np, 0);
                                        session.graph().set_output_node(np);
                                        onode = session.graph().find_node(np);
                                    }
                                    if (onode) {
                                        nlohmann::json arr = nlohmann::json::array();
                                        try { arr = nlohmann::json::parse(sx::graph::param_str(*onode, "strokes_json", "[]")); } catch (...) {}
                                        arr.push_back({{"x", wx}, {"z", wz}, {"radius", tool_3d_radius}, {"zone", kZoneNames[tool_3d_mode]}, {"strength", 1.0f}});
                                        session.graph().set_param(onode->id, "strokes_json", arr.dump());
                                        needs_cook = true;
                                    }
                                }
                            }
                        }
                    }
                    if (ImGui::IsMouseDragging(ImGuiMouseButton_Right)) {
                        const ImVec2 d = ImGui::GetIO().MouseDelta;
                        camera3d.yaw_rad -= d.x * 0.008f;
                        camera3d.pitch_rad = std::clamp(camera3d.pitch_rad + d.y * 0.008f, 0.08f, 1.48f);
                        needs_preview = true;
                    }
                    const float wheel = ImGui::GetIO().MouseWheel;
                    if (std::abs(wheel) > 1e-4f) {
                        camera3d.distance = std::clamp(camera3d.distance * (wheel > 0.0f ? 0.88f : 1.14f), 5.0f, 5000.0f);
                        needs_preview = true;
                    }
                }
            } else {
                ImGui::TextUnformatted("No preview texture yet.");
            }
        }
        ImGui::End();

        // 3. Inspector Panel
        if (ImGui::Begin("Inspector")) {
            sx::graph::NodeId sel_id = node_state.selection.empty()
                                           ? session.graph().output_node()
                                           : static_cast<sx::graph::NodeId>(node_state.selection.front());
            if (auto* node = session.graph().find_node(sel_id)) {
                ImGui::Text("Node #%llu (%s)", static_cast<unsigned long long>(node->id), node->type.c_str());
                if (ImGui::Button("Set As Output")) {
                    session.graph().set_output_node(node->id);
                    needs_cook = true;
                }
                ImGui::Separator();

                for (auto& [pname, pval] : node->params) {
                    if (auto* iv = std::get_if<int64_t>(&pval)) {
                        int tmp = static_cast<int>(*iv);
                        if (ImGui::DragInt(pname.c_str(), &tmp, 1.0f)) {
                            *iv = static_cast<int64_t>(tmp);
                            needs_cook = true;
                        }
                    } else if (auto* dv = std::get_if<double>(&pval)) {
                        float tmp = static_cast<float>(*dv);
                        if (ImGui::DragFloat(pname.c_str(), &tmp, 0.05f)) {
                            *dv = static_cast<double>(tmp);
                            needs_cook = true;
                        }
                    } else if (auto* bv = std::get_if<bool>(&pval)) {
                        if (ImGui::Checkbox(pname.c_str(), bv)) {
                            needs_cook = true;
                        }
                    } else if (auto* sv = std::get_if<std::string>(&pval)) {
                        char buf[4096];
                        std::snprintf(buf, sizeof(buf), "%s", sv->c_str());
                        if (sv->find('\n') != std::string::npos || pname == "code") {
                            if (ImGui::InputTextMultiline(pname.c_str(), buf, sizeof(buf), ImVec2(-1, 220))) {
                                *sv = buf;
                                needs_cook = true;
                            }
                        } else if (ImGui::InputText(pname.c_str(), buf, sizeof(buf))) {
                            *sv = buf;
                            needs_cook = true;
                        }
                    }
                }
            }
        }
        ImGui::End();

        // 4. Wrangle Code Editor (CyUI::CodeEditor for Slang GPU & Python Wrangle)
        if (ImGui::Begin("Wrangle Code Editor (Slang / Python)")) {
            sx::graph::NodeId sel_id = node_state.selection.empty()
                                           ? session.graph().output_node()
                                           : static_cast<sx::graph::NodeId>(node_state.selection.front());
            auto* sel_node = session.graph().find_node(sel_id);
            const bool is_wrangle = sel_node && sel_node->params.contains("code");

            if (ImGui::Button("+ Add Slang Wrangle")) {
                const auto cur_out = session.graph().output_node();
                const auto nw = session.graph().add_node("slang.wrangle_heightfield", session.registry(), "SlangWrangle", 980.0f, 120.0f);
                if (cur_out != 0) session.graph().connect(cur_out, 0, nw, 0);
                session.graph().set_output_node(nw);
                node_state.selection = {static_cast<cyui::ItemId>(nw)};
                wrangle_loaded_node = 0;
                needs_cook = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("+ Add Python Wrangle")) {
                const auto cur_out = session.graph().output_node();
                const auto nw = session.graph().add_node("python.wrangle", session.registry(), "PythonWrangle", 980.0f, 240.0f);
                if (cur_out != 0) session.graph().connect(cur_out, 0, nw, 0);
                session.graph().set_output_node(nw);
                node_state.selection = {static_cast<cyui::ItemId>(nw)};
                wrangle_loaded_node = 0;
                needs_cook = true;
            }

            if (is_wrangle) {
                auto* code_str = std::get_if<std::string>(&sel_node->params.at("code"));
                if (code_str && wrangle_loaded_node != sel_node->id) {
                    wrangle_editor.setLanguageForPath(sel_node->type == "python.wrangle" ? "wrangle.py" : "wrangle.hlsl");
                    wrangle_editor.setText(*code_str, true);
                    wrangle_loaded_node = sel_node->id;
                }
                ImGui::SameLine();
                if (ImGui::Button("Apply & Cook")) {
                    if (code_str) {
                        *code_str = wrangle_editor.text();
                        needs_cook = true;
                    }
                }
                ImGui::Separator();
                wrangle_editor.draw("seedxel_wrangle_ed", ImGui::GetContentRegionAvail());
            } else {
                ImGui::TextDisabled("Select a slang.wrangle_heightfield or python.wrangle node (or click + Add above).");
            }
        }
        ImGui::End();

        // 5. Geometry Spreadsheet (CyUI::DataGrid)
        if (ImGui::Begin("Geometry Spreadsheet (CyUI::DataGrid)")) {
            static const char* kTabLabels[] = {"Points", "Buildings", "Instances", "Nav Waypoints", "Micro-Details (cm)"};
            for (int t = 0; t < 5; ++t) {
                if (t > 0) ImGui::SameLine();
                if (ImGui::RadioButton(kTabLabels[t], sheet_tab == t)) {
                    sheet_tab = t;
                }
            }
            if (sheet_revision != cook_revision || last_sheet_tab != sheet_tab) {
                rebuild_spreadsheet();
            }
            cyui::GridOptions gopts;
            gopts.readOnly = true;
            gopts.toolbar = false;
            cyui::dataGrid("seedxel_geo_grid", sheet_state, sheet_model, ImGui::GetContentRegionAvail(), gopts);
        }
        ImGui::End();

        // 6. Training Studio & Profiler (CyUI::Plots + In-Process CyNNL Trainer)
        if (ImGui::Begin("Training Studio & GPU Profiler (CyUI::Plots)")) {
            if (ImGui::Button("Train CyNNL Erosion Surrogate (C++20)")) {
                session.graph() = sx::graph::Graph{};
                const auto n_tr = session.graph().add_node("ai.train_cynnl_surrogate", session.registry(), "CyNNLTrainer", 120.0f, 120.0f);
                session.graph().set_output_node(n_tr);
                camera_auto_frame = true;
                needs_cook = true;
            }
            if (last_cook.output.neural_report && !last_cook.output.neural_report->train_loss_history.empty()) {
                const auto& nr = *last_cook.output.neural_report;
                ImGui::SameLine();
                ImGui::Text("Model: %s | CyNNL=%s | Train %.1f ms | Infer %.2f ms",
                            nr.model_name.c_str(), nr.used_cynnl ? "ON" : "Fallback", nr.train_ms, nr.infer_ms);

                std::vector<cyui::Point> train_pts, val_pts;
                double max_y = 0.01;
                for (std::size_t i = 0; i < nr.train_loss_history.size(); ++i) {
                    const double y = nr.train_loss_history[i];
                    train_pts.push_back({static_cast<double>(i + 1), y});
                    max_y = std::max(max_y, y);
                }
                for (std::size_t i = 0; i < nr.val_loss_history.size(); ++i) {
                    const double y = nr.val_loss_history[i];
                    val_pts.push_back({static_cast<double>(i + 1), y});
                    max_y = std::max(max_y, y);
                }
                loss_plot_state.x.range = {1.0, std::max(2.0, static_cast<double>(train_pts.size()))};
                loss_plot_state.y.range = {0.0, max_y * 1.1};
                std::vector<cyui::PlotSeries> s(2);
                s[0] = {1, "Train MSE", train_pts, cyui::PlotStyle::line, 0};
                s[1] = {2, "Val MSE", val_pts, cyui::PlotStyle::line, 2};
                cyui::plot("cynnl_loss_plot", loss_plot_state, s, ImVec2(0, 170));
            }

            ImGui::Separator();
            if (!last_cook.profiles.empty()) {
                std::vector<cyui::Point> tot_pts, gpu_pts;
                double max_ms = 0.5;
                for (std::size_t i = 0; i < last_cook.profiles.size(); ++i) {
                    tot_pts.push_back({static_cast<double>(i + 1), last_cook.profiles[i].total_ms});
                    gpu_pts.push_back({static_cast<double>(i + 1), last_cook.profiles[i].gpu_ms});
                    max_ms = std::max(max_ms, last_cook.profiles[i].total_ms);
                }
                prof_plot_state.x.range = {0.5, static_cast<double>(last_cook.profiles.size()) + 0.5};
                prof_plot_state.y.range = {0.0, max_ms * 1.15};
                std::vector<cyui::PlotSeries> ps(2);
                ps[0] = {10, "Total ms", tot_pts, cyui::PlotStyle::bars, 1};
                ps[1] = {11, "GPU ms", gpu_pts, cyui::PlotStyle::bars, 3};
                cyui::plot("node_prof_plot", prof_plot_state, ps, ImVec2(0, 140));
            }

            if (ImGui::BeginTable("node_prof", 7, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg)) {
                ImGui::TableSetupColumn("Node");
                ImGui::TableSetupColumn("Type");
                ImGui::TableSetupColumn("Backend");
                ImGui::TableSetupColumn("Cache");
                ImGui::TableSetupColumn("Total (ms)");
                ImGui::TableSetupColumn("GPU (ms)");
                ImGui::TableSetupColumn("PCIe (Up/Dn KB)");
                ImGui::TableHeadersRow();
                for (const auto& p : last_cook.profiles) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::Text("#%llu", static_cast<unsigned long long>(p.node_id));
                    ImGui::TableSetColumnIndex(1);
                    ImGui::TextUnformatted(p.node_type.c_str());
                    ImGui::TableSetColumnIndex(2);
                    ImGui::TextUnformatted(p.used_gpu ? "Vulkan GPU" : "CPU");
                    ImGui::TableSetColumnIndex(3);
                    ImGui::TextUnformatted(p.cache_hit ? "HIT" : "MISS");
                    ImGui::TableSetColumnIndex(4);
                    ImGui::Text("%.3f", p.total_ms);
                    ImGui::TableSetColumnIndex(5);
                    ImGui::Text("%.3f", p.gpu_ms);
                    ImGui::TableSetColumnIndex(6);
                    ImGui::Text("%.0f / %.0f",
                                static_cast<double>(p.pcie_upload_bytes) / 1024.0,
                                static_cast<double>(p.pcie_download_bytes) / 1024.0);
                }
                ImGui::EndTable();
            }
        }
        ImGui::End();

        // 7. Save/Open Graph Modal (CyUI::FilePicker)
        if (show_file_picker) {
            if (ImGui::Begin(file_picker_save_mode ? "Save Seedxel Graph (.sxg)" : "Open Seedxel Graph (.sxg)", &show_file_picker)) {
                cyui::FilePickerOptions fopts;
                fopts.mode = file_picker_save_mode ? cyui::FilePickerMode::saveFile : cyui::FilePickerMode::openFile;
                fopts.root = fp_state.directory.size() >= 2 && fp_state.directory[1] == ':'
                                 ? fp_state.directory.substr(0, 3)
                                 : "/";
                fopts.filters = {{"Seedxel Graphs (.sxg)", {".sxg", ".json"}}, {"All Files", {}}};
                const auto fpres = cyui::filePicker("seedxel_fp", fp_state, fp_listing, ImGui::GetContentRegionAvail(), fopts);
                if (fpres.navigate && !fpres.directory.empty()) {
                    fp_state.directory = fpres.directory;
                    refresh_file_listing(fp_state.directory);
                }
                if (fpres.cancelled) {
                    show_file_picker = false;
                } else if (fpres.accepted && !fpres.paths.empty()) {
                    const std::string chosen = fpres.paths.front();
                    if (file_picker_save_mode) {
                        std::ofstream out(chosen);
                        if (out) {
                            out << session.graph().to_json().dump(2) << '\n';
                            out.close();
                            if (out) {
                                saved_graph = session.graph().to_json();
                                status_message = "Saved graph -> " + chosen;
                            } else status_message = "Save failed: " + chosen;
                        } else {
                            status_message = "Save failed: " + chosen;
                        }
                    } else {
                        std::ifstream in(chosen);
                        if (in) {
                            try {
                                nlohmann::json j;
                                in >> j;
                                sx::graph::Graph loaded;
                                std::string lerr;
                                if (sx::graph::Graph::from_json(j, session.registry(), loaded, &lerr)) {
                                    session.graph() = std::move(loaded);
                                    history.reset(session.graph());
                                    camera_auto_frame = true;
                                    needs_cook = true;
                                    saved_graph = session.graph().to_json();
                                    status_message = "Loaded graph <- " + chosen;
                                } else {
                                    status_message = "Load error: " + lerr;
                                }
                            } catch (const std::exception& e) {
                                status_message = std::string("Invalid JSON: ") + e.what();
                            }
                        }
                    }
                    show_file_picker = false;
                }
            }
            ImGui::End();
        }

        // 8. AI Copilot & MCP Command Console (CyUI::Terminal)
        if (ImGui::Begin("AI Copilot & MCP Console (CyUI::Terminal)")) {
            if (ImGui::SmallButton("Unified World")) run_copilot("unified");
            ImGui::SameLine();
            if (ImGui::SmallButton("+ River")) run_copilot("add river");
            ImGui::SameLine();
            if (ImGui::SmallButton("Winter")) run_copilot("winter");
            ImGui::SameLine();
            if (ImGui::SmallButton("+ Ruins")) run_copilot("ruins");
            ImGui::SameLine();
            if (ImGui::SmallButton("+ Cloth")) run_copilot("cloth");
            ImGui::SameLine();
            if (ImGui::SmallButton("+ Crowd")) run_copilot("crowd");
            ImGui::SameLine();
            if (ImGui::SmallButton("Help")) run_copilot("help");

            ImGui::SetNextItemWidth(std::max(120.0f, ImGui::GetContentRegionAvail().x - 70.0f));
            const bool enter = ImGui::InputText("##copilot_cmd", copilot_input, sizeof(copilot_input),
                                                ImGuiInputTextFlags_EnterReturnsTrue);
            ImGui::SameLine();
            if (ImGui::Button("Run") || enter) {
                run_copilot(copilot_input);
                copilot_input[0] = '\0';
            }
            ImGui::Separator();
            cyui::TerminalOptions topts;
            topts.interactive = false;
            cyui::terminalView("seedxel_copilot_term", copilot_term, copilot_term_state, ImGui::GetContentRegionAvail(), topts);
        }
        ImGui::End();

        ImGui::Render();
        ImDrawData* draw_data = ImGui::GetDrawData();

        // Render frame to swapchain
        VkSemaphore image_acquired = wd.FrameSemaphores[wd.SemaphoreIndex].ImageAcquiredSemaphore;
        VkSemaphore render_complete = wd.FrameSemaphores[wd.SemaphoreIndex].RenderCompleteSemaphore;
        VkResult err = vkAcquireNextImageKHR(
            session.gpu().device(), wd.Swapchain, UINT64_MAX, image_acquired, VK_NULL_HANDLE, &wd.FrameIndex);
        if (err == VK_ERROR_OUT_OF_DATE_KHR || err == VK_SUBOPTIMAL_KHR) {
            rebuild_swapchain = true;
            continue;
        }

        ImGui_ImplVulkanH_Frame* fd = &wd.Frames[wd.FrameIndex];
        vkWaitForFences(session.gpu().device(), 1, &fd->Fence, VK_TRUE, UINT64_MAX);
        vkResetFences(session.gpu().device(), 1, &fd->Fence);
        vkResetCommandPool(session.gpu().device(), fd->CommandPool, 0);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(fd->CommandBuffer, &bi);

        VkClearValue clear{};
        clear.color = {{0.10f, 0.11f, 0.13f, 1.0f}};
        VkRenderPassBeginInfo rpbi{};
        rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass = wd.RenderPass;
        rpbi.framebuffer = fd->Framebuffer;
        rpbi.renderArea.extent = {static_cast<uint32_t>(wd.Width), static_cast<uint32_t>(wd.Height)};
        rpbi.clearValueCount = 1;
        rpbi.pClearValues = &clear;
        vkCmdBeginRenderPass(fd->CommandBuffer, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        ImGui_ImplVulkan_RenderDrawData(draw_data, fd->CommandBuffer);

        vkCmdEndRenderPass(fd->CommandBuffer);
        vkEndCommandBuffer(fd->CommandBuffer);

        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &image_acquired;
        si.pWaitDstStageMask = &wait_stage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &fd->CommandBuffer;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &render_complete;
        vkQueueSubmit(session.gpu().graphics_queue(), 1, &si, fd->Fence);

        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &render_complete;
        pi.swapchainCount = 1;
        pi.pSwapchains = &wd.Swapchain;
        pi.pImageIndices = &wd.FrameIndex;
        err = vkQueuePresentKHR(session.gpu().graphics_queue(), &pi);
        if (err == VK_ERROR_OUT_OF_DATE_KHR || err == VK_SUBOPTIMAL_KHR) {
            rebuild_swapchain = true;
        }
        if (err == VK_SUCCESS && last_cook.ok) {
            installation.first_frame();
            if (request_update && !installation.busy()) {
                request_update = false;
                installation.open_updates();
            }
        }
        wd.SemaphoreIndex = (wd.SemaphoreIndex + 1) % wd.SemaphoreCount;
    }

    vkDeviceWaitIdle(session.gpu().device());
    preview_tex.destroy(session.gpu().device(), session.gpu().allocator());
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    vkDestroyCommandPool(session.gpu().device(), upload_pool, nullptr);
    ImGui_ImplVulkanH_DestroyWindow(session.gpu().instance(), session.gpu().device(), &wd, nullptr);
    SDL_DestroyWindow(window);
    return 0;
}
