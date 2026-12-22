#include "background_worker.hpp"
#include "installation.hpp"
#include "preview_slot.hpp"
#include "scene_job.hpp"
#include "studio_document.hpp"

#include "sx/core/image_io.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/runtime.hpp"
#include "sx/gpu/gpu_device.hpp"
#include "sx/io/exchange.hpp"
#include "sx/mcp/live_link.hpp"
#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <imgui.h>
#include <imgui_internal.h>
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
#include <array>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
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

// Dear ImGui reports the result of its own Vulkan calls here.
VkResult g_imgui_error = VK_SUCCESS;

void check_vk_result(VkResult err) {
    if (err < 0) g_imgui_error = err;
}

std::string generic_utf8(const std::filesystem::path& path) {
    std::string text = sx::path_to_utf8(path);
    std::replace(text.begin(), text.end(), '\\', '/');
    return text;
}

int grow_string(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* text = static_cast<std::string*>(data->UserData);
        text->resize(static_cast<std::size_t>(data->BufTextLen));
        data->Buf = text->data();
    }
    return 0;
}

// Text fields without a length limit.
bool input_text(const char* label, std::string& text, bool multiline) {
    if (multiline) {
        return ImGui::InputTextMultiline(label, text.data(), text.capacity() + 1, ImVec2(-1, 220),
                                         ImGuiInputTextFlags_CallbackResize, grow_string, &text);
    }
    return ImGui::InputText(label, text.data(), text.capacity() + 1, ImGuiInputTextFlags_CallbackResize, grow_string, &text);
}

struct PaintTool {
    const char* zone; // zone of edit.paint_zone_mask
    const char* label;
    ImU32 color;
};

// Index 0 is the camera; the road tool comes last and has a node of its own.
constexpr PaintTool kTools[] = {
    {"", "Orbit", 0},
    {"Park", "Park", IM_COL32(120, 200, 90, 255)},
    {"Downtown", "Downtown", IM_COL32(90, 150, 240, 255)},
    {"Commercial", "Commercial", IM_COL32(240, 150, 60, 255)},
    {"Residential", "Residential", IM_COL32(240, 220, 110, 255)},
    {"Industrial", "Industrial", IM_COL32(170, 130, 200, 255)},
    {"Historic", "Historic", IM_COL32(200, 110, 80, 255)},
    {"Forest", "Forest", IM_COL32(40, 130, 60, 255)},
    {"Water", "Water", IM_COL32(60, 170, 230, 255)},
    {"Density", "Density", IM_COL32(230, 90, 160, 255)},
    {"Raise", "Raise", IM_COL32(230, 230, 230, 255)},
    {"Lower", "Lower", IM_COL32(120, 120, 120, 255)},
    {"Erase", "Erase", IM_COL32(230, 60, 60, 255)},
    {"", "Draw Road", IM_COL32(255, 200, 40, 255)},
};
constexpr int kRoadTool = static_cast<int>(std::size(kTools)) - 1;

// Used when no layout is stored yet.
void default_layout(ImGuiID dock) {
    ImGuiID centre = dock;
    const ImGuiID right = ImGui::DockBuilderSplitNode(centre, ImGuiDir_Right, 0.24f, nullptr, &centre);
    const ImGuiID bottom = ImGui::DockBuilderSplitNode(centre, ImGuiDir_Down, 0.34f, nullptr, &centre);
    ImGuiID right_top = right;
    const ImGuiID right_bottom = ImGui::DockBuilderSplitNode(right, ImGuiDir_Down, 0.36f, nullptr, &right_top);
    ImGuiID bottom_left = bottom;
    const ImGuiID bottom_right = ImGui::DockBuilderSplitNode(bottom, ImGuiDir_Right, 0.42f, nullptr, &bottom_left);
    ImGui::DockBuilderDockWindow("Viewport Preview (Vulkan + Slang)", centre);
    ImGui::DockBuilderDockWindow("Inspector", right_top);
    ImGui::DockBuilderDockWindow("Paint", right_bottom);
    ImGui::DockBuilderDockWindow("Destruction Timeline", bottom_right);
    ImGui::DockBuilderDockWindow("Geometry Spreadsheet (CyUI::DataGrid)", bottom_right);
    ImGui::DockBuilderDockWindow("Training Studio & GPU Profiler (CyUI::Plots)", bottom_right);
    ImGui::DockBuilderDockWindow("AI Copilot & MCP Console (CyUI::Terminal)", bottom_right);
    ImGui::DockBuilderDockWindow("Procedural Graph", bottom_left);
    ImGui::DockBuilderDockWindow("Wrangle Code Editor (Slang / Python)", bottom_left);
    ImGui::DockBuilderFinish(dock);
}

ImU32 zone_color(const std::string& zone) {
    for (const auto& tool : kTools) {
        if (zone == tool.zone && !zone.empty()) return tool.color;
    }
    return IM_COL32(255, 255, 255, 255);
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
    std::string updated_from, startup_file;
    bool request_update = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--cy-updated-from" && i + 1 < argc) updated_from = argv[++i];
        else if (arg == "--check-for-updates") request_update = true;
        else if (!arg.starts_with("--")) startup_file = sx::path_to_utf8(std::filesystem::absolute(sx::path_from_utf8(arg)));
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
    init_info.DescriptorPoolSize = 64;
    init_info.MinImageCount = 2;
    init_info.ImageCount = wd.ImageCount;
    init_info.PipelineInfoMain.RenderPass = wd.RenderPass;
    init_info.PipelineInfoMain.Subpass = 0;
    init_info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    init_info.CheckVkResultFn = check_vk_result;
    ImGui_ImplVulkan_Init(&init_info);

    const std::shared_ptr<sx::gpu::GpuDevice> device = session.gpu().shared_device();
    const auto acquire_next_image = reinterpret_cast<PFN_vkAcquireNextImageKHR>(vkGetDeviceProcAddr(device->device, "vkAcquireNextImageKHR"));
    const auto queue_present = reinterpret_cast<PFN_vkQueuePresentKHR>(vkGetDeviceProcAddr(device->device, "vkQueuePresentKHR"));

    cyui::NodeState node_state;
    cyui::CodeEditor wrangle_editor;
    sx::graph::NodeId wrangle_loaded_node = 0;
    std::string wrangle_base, wrangle_base_text;            // code of the node at load time, and as the editor returns it
    std::map<sx::graph::NodeId, std::string> wrangle_drafts; // edited code that is not applied yet
    bool wrangle_focused = false;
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
        std::filesystem::directory_iterator it(sx::path_from_utf8(dir), std::filesystem::directory_options::skip_permission_denied, ec);
        if (ec) fp_listing.error = ec.message();
        for (; !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
            std::error_code entry_error;
            cyui::FileEntry fe;
            fe.id = fid++;
            fe.name = sx::path_to_utf8(it->path().filename());
            fe.directory = it->is_directory(entry_error);
            const auto bytes = fe.directory ? 0u : it->file_size(entry_error);
            fe.bytes = entry_error ? 0u : static_cast<std::uint64_t>(bytes);
            fp_listing.entries.push_back(std::move(fe));
        }
    };
    fp_state.directory = generic_utf8(std::filesystem::current_path());
    fp_state.pathText = fp_state.directory;
    fp_state.filename = "world.sxg";
    bool brush_paint_mode = false;
    float brush_radius = 0.08f;
    float brush_height_delta = 18.0f;

    // Phase 11: AI Copilot & MCP Terminal (CyUI::Terminal)
    cyui::Terminal copilot_term({100, 18}, 2000);
    cyui::TerminalViewState copilot_term_state;
    std::string copilot_input;

    sx::graph::CookReport last_cook;
    std::array<sx::studio::PreviewSlot, 2> slots;
    std::size_t front = 0; // slot on screen
    sx::studio::TerrainHeights terrain_heights;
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
    float section_height_3d = 0.0f;
    float wind_strength_3d = 0.0f;
    float wind_direction_3d = 0.0f;
    float wind_time_3d = 0.0f;
    bool animate_wind = true;
    std::string status_message = "Ready";

    // Document state
    std::string document_path; // UTF-8, empty until the graph is saved or opened
    bool document_dirty = false;
    bool history_pending = false; // an edit is in progress or not recorded yet
    std::function<void()> after_prompt, after_save;
    bool open_unsaved_prompt = false;

    const auto wrangle_has_draft = [&] {
        if (!wrangle_drafts.empty()) return true;
        return session.graph().find_node(wrangle_loaded_node) && wrangle_editor.text() != wrangle_base_text;
    };
    const auto refresh_title = [&] {
        const std::string name = document_path.empty() ? "Untitled" : sx::path_to_utf8(sx::path_from_utf8(document_path).filename());
        const std::string title = name + (document_dirty ? "*" : "") + " - Seedxel Studio";
        SDL_SetWindowTitle(window, title.c_str());
    };
    // Any change of the graph. It is recorded in the history once the widget or the brush is released.
    const auto edited = [&](bool recook = true) {
        history_pending = true;
        if (recook) needs_cook = true;
    };
    const auto record_history = [&] {
        history.push(session.graph());
        history_pending = false;
        document_dirty = session.graph().to_json() != saved_graph;
        refresh_title();
    };
    // The nodes may be other ones than before under the same ids: nothing the editor holds belongs to them.
    const auto forget_wrangle = [&] {
        wrangle_loaded_node = 0;
        wrangle_base.clear();
        wrangle_base_text.clear();
        wrangle_drafts.clear();
    };
    const auto scene_replaced = [&] {
        forget_wrangle();
        node_state.selection.clear();
        camera_auto_frame = true;
        edited();
    };
    // A demo is another document: saving it must not overwrite the open file.
    const auto new_document = [&] {
        document_path.clear();
        scene_replaced();
    };
    const auto step_history = [&](bool redo) {
        if (history_pending) record_history();
        if (redo ? !history.can_redo() : !history.can_undo()) return;
        std::string error;
        if (redo ? history.redo(session.graph(), session.registry(), &error)
                 : history.undo(session.graph(), session.registry(), &error)) {
            forget_wrangle();
            needs_cook = true;
            document_dirty = session.graph().to_json() != saved_graph;
            refresh_title();
            status_message = std::string(redo ? "Redo (" : "Undo (") + std::to_string(history.cursor() + 1) + "/" + std::to_string(history.size()) + ")";
        } else {
            status_message = std::string(redo ? "Redo failed: " : "Undo failed: ") + error;
        }
    };
    const auto store_wrangle_draft = [&] {
        if (!session.graph().find_node(wrangle_loaded_node)) return;
        const std::string text = wrangle_editor.text();
        if (text != wrangle_base_text) wrangle_drafts[wrangle_loaded_node] = text;
        else wrangle_drafts.erase(wrangle_loaded_node);
    };
    const auto save_document = [&](const std::string& path) {
        // Code typed in the wrangle editor belongs to the document.
        store_wrangle_draft();
        for (const auto& [id, code] : wrangle_drafts) {
            if (session.graph().set_param(id, "code", code)) edited();
        }
        forget_wrangle();
        if (history_pending) record_history();
        const auto json = session.graph().to_json();
        std::string error;
        if (!sx::studio::write_file_atomic(path, json.dump(2) + "\n", &error)) {
            status_message = "Save failed: " + path + " (" + error + ")";
            return false;
        }
        saved_graph = json;
        document_path = path;
        document_dirty = false;
        refresh_title();
        status_message = "Saved graph -> " + path;
        return true;
    };
    const auto open_document = [&](const std::string& path) {
        const auto text = sx::studio::read_file(path);
        if (!text) {
            status_message = "Cannot read " + path;
            return;
        }
        const auto json = nlohmann::json::parse(*text, nullptr, false);
        if (json.is_discarded()) {
            status_message = "Not a Seedxel graph (invalid JSON): " + path;
            return;
        }
        sx::graph::Graph loaded;
        std::string error;
        bool ok = false;
        try {
            ok = sx::graph::Graph::from_json(json, session.registry(), loaded, &error);
        } catch (const std::exception& e) {
            error = e.what();
        }
        if (!ok) {
            status_message = "Load error: " + error;
            return;
        }
        loaded.adopt_cache(session.graph());
        session.graph() = std::move(loaded);
        history.reset(session.graph());
        scene_replaced();
        history_pending = false;
        saved_graph = session.graph().to_json();
        document_path = path;
        document_dirty = false;
        refresh_title();
        status_message = "Loaded graph <- " + path;
    };
    const auto show_picker = [&](bool save) {
        file_picker_save_mode = save;
        show_file_picker = true;
        refresh_file_listing(fp_state.directory);
    };
    const auto save_or_ask = [&] {
        if (document_path.empty()) {
            show_picker(true);
            return;
        }
        if (save_document(document_path) && after_save) std::exchange(after_save, nullptr)();
    };
    // Runs `action` at once, or after the user has decided what to do with unsaved changes.
    const auto guard_unsaved = [&](std::function<void()> action) {
        if (history_pending) record_history();
        if (!document_dirty && !wrangle_has_draft()) {
            action();
            return;
        }
        after_prompt = std::move(action);
        open_unsaved_prompt = true;
    };
    refresh_title();
    if (!startup_file.empty()) open_document(startup_file);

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
        if (changed) scene_replaced();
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

    sx::mcp::LiveLinkServer live_link;
    int tool_3d_mode = 0;
    float tool_3d_radius = 45.0f;
    float tool_3d_strength = 1.0f;
    std::optional<sx::Vec3f> last_stroke; // while the brush is down
    std::string paint_text;               // strokes shown over the picture, parsed from this text
    nlohmann::json paint_strokes = nlohmann::json::array();

    uint32_t timeline_frames = 0; // of the destruction in the last cook
    int timeline_frame = 0;
    float timeline_time = 0.0f;
    float timeline_speed = 1.0f;
    bool timeline_play = false, timeline_loop = true;

    std::deque<std::string> live_files; // GLB files published to the live link, oldest first
    using ExportTask = std::function<std::string(const sx::GeometryContainer&, const sx::graph::EvalContext&)>;
    std::deque<ExportTask> exports;
    sx::studio::BackgroundWorker worker; // after everything its completions touch

    constexpr uint32_t kPictureWidth = 768, kPictureHeight = 576;

    const auto finish_scene = [&](const std::shared_ptr<sx::studio::SceneJob>& job, const std::string& error) {
        if (job->cook) session.graph().adopt_cache(job->graph);
        if (!error.empty()) {
            status_message = "Internal error: " + error;
            return;
        }
        if (job->cook) {
            if (!job->report.ok) {
                last_cook.ok = false; // the last good result stays on screen
                last_cook.error = job->report.error;
                last_cook.profiles = job->report.profiles;
                status_message = "Cook error: " + job->report.error;
                return;
            }
            const auto previous = last_cook.output.destruction;
            last_cook = std::move(job->report);
            terrain_heights = std::move(job->heights);
            ++cook_revision;
            if (last_cook.output.destruction != previous) {
                timeline_frames = last_cook.output.destruction ? sx::studio::destruction_frame_count(*last_cook.output.destruction) : 0u;
                timeline_frame = timeline_frames > 0 ? static_cast<int>(timeline_frames) - 1 : 0;
                timeline_play = false;
            }
        }
        const std::string cook_text = "Cook " + std::to_string(last_cook.total_ms) + " ms | ";
        if (job->picture_ok) {
            std::string upload_error;
            auto& back = slots[1u - front];
            const bool shown = job->in_target || (back.resize(*device, job->width, job->height, &upload_error) &&
                                                  back.upload(*device, job->pixels, &upload_error));
            if (shown) front = 1u - front;
            else status_message = "Preview failed: " + upload_error;
            if (shown && job->view_3d) {
                const auto& st = job->stats;
                if (job->options.auto_frame) camera3d = st.used_camera;
                status_message = cook_text +
                                 (st.used_cyveyl ? ("Cyveyl 2.4 [" + st.cyveyl_mode_name + (st.cache_hit ? " CACHED] " : "] ")) : "Vulkan ") +
                                 std::to_string(st.triangles) + " tris | Inst " + std::to_string(st.instances_visible) + "/" +
                                 std::to_string(st.instances_submitted) + (st.used_shadows ? " | PCF Shadows" : "") + " (" +
                                 std::to_string(st.gpu_ms) + " ms)";
            } else if (shown) {
                status_message = cook_text + "2D Preview (" + (job->layer_on_gpu ? "GPU" : "CPU") + ") " + std::to_string(job->layer_ms) + " ms";
            }
        } else {
            status_message = "Preview failed: " + job->picture_error;
        }
        if (job->cook && !job->live_glb.empty()) {
            if (!job->live_error.empty()) {
                status_message = "Live-Link export failed: " + job->live_error;
                return;
            }
            sx::mcp::LiveLinkSceneUpdate upd;
            upd.revision = cook_revision;
            upd.scene_name = "SeedxelStudioLive";
            upd.glb_path = job->live_glb;
            upd.buildings = last_cook.output.city ? sx::mcp::standing_building_count(*last_cook.output.city) : 0u;
            if (const auto& package = last_cook.output.game_package; package && !package->manifest_path.empty()) {
                std::error_code ec;
                const auto manifest = std::filesystem::absolute(sx::path_from_utf8(package->manifest_path), ec);
                if (!ec) upd.world_package_path = sx::path_to_utf8(manifest);
            }
            upd.triangles = job->live_triangles;
            upd.instances = last_cook.output.instances ? last_cook.output.instances->count() : 0u;
            live_link.broadcast_scene_update(upd);
            // A client may still be reading the previous files.
            live_files.push_back(job->live_glb);
            while (live_files.size() > 3) {
                std::error_code ec;
                std::filesystem::remove(sx::path_from_utf8(live_files.front()), ec);
                live_files.pop_front();
            }
        }
    };

    const auto launch_scene = [&] {
        auto job = std::make_shared<sx::studio::SceneJob>();
        job->cook = needs_cook;
        job->geometry = last_cook.output;
        job->context = session.eval_context();
        job->registry = &session.registry();
        job->view_3d = view_3d;
        job->layer_view = viz_mode;
        auto& o = job->options;
        o.width = kPictureWidth;
        o.height = kPictureHeight;
        o.mode = std::min(viz_mode, 2u);
        o.enable_shadows = enable_shadows_3d;
        o.time_of_day = time_of_day_3d;
        o.rain_wetness = rain_wetness_3d;
        o.section_height_m = sx::studio::section_height_at(last_cook.output, camera3d.target.x, camera3d.target.z, section_height_3d);
        o.wind_strength = wind_strength_3d;
        o.wind_direction_deg = wind_direction_3d;
        o.wind_time_s = wind_time_3d;
        o.backend = static_cast<sx::viewport::RenderBackend>(render_backend_3d);
        o.cyveyl_mode = static_cast<sx::viewport::CyveylMode>(cyveyl_mode_3d);
        o.auto_frame = camera_auto_frame;
        o.camera = camera3d;
        // Cyveyl takes seconds to start: something is on screen in the meantime.
        const bool stand_in = view_3d && slots[front].image == VK_NULL_HANDLE && o.backend == sx::viewport::RenderBackend::Auto;
        if (stand_in) o.backend = sx::viewport::RenderBackend::NativeVulkan;
        if (timeline_frames > 0 && timeline_frame + 1 < static_cast<int>(timeline_frames)) {
            job->destruction_frame = static_cast<uint32_t>(timeline_frame);
        }
        if (view_3d) {
            std::string error;
            if (!slots[1u - front].resize(*device, kPictureWidth, kPictureHeight, &error)) {
                status_message = "Preview failed: " + error;
                needs_preview = needs_cook = false;
                return;
            }
            job->target = slots[1u - front];
            camera_auto_frame = false;
        }
        if (needs_cook) {
            job->graph = session.graph();
            session.graph().clear_cache(); // comes back with the finished job
            if (live_link.is_running() && live_link.client_count() > 0) {
                const std::string name = "seedxel_livelink_live_" + std::to_string(cook_revision + 1u) + ".glb";
                job->live_glb = sx::path_to_utf8(std::filesystem::current_path() / name);
            }
        }
        needs_cook = false;
        needs_preview = stand_in;
        worker.start([job] { job->run(); }, [&, job](const std::string& error) { finish_scene(job, error); });
    };

    const auto launch_export = [&] {
        auto message = std::make_shared<std::string>();
        worker.start([task = std::move(exports.front()), geometry = last_cook.output, context = session.eval_context(),
                      message] { *message = task(geometry, context); },
                     [&, message](const std::string& error) { status_message = error.empty() ? *message : "Export failed: " + error; });
        exports.pop_front();
    };

    // Not recoverable without a new device: keep the work and leave.
    const auto gpu_is_gone = [&](const std::string& error) {
        const std::string graph = session.graph().to_json().dump(2);
        std::string where;
        if (installation.projects().empty()) {
            const std::string path = generic_utf8(std::filesystem::current_path() / "seedxel_recovery.sxg");
            std::string failure;
            where = sx::studio::write_file_atomic(path, graph + "\n", &failure) ? "The graph is saved in " + path
                                                                               : "The graph could not be saved: " + failure;
        } else {
            where = installation.save_recovery(graph, wrangle_has_draft() ? wrangle_editor.text() : std::string{})
                        ? "The graph is saved in the Projects folder." : installation.message();
        }
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Seedxel", ("The graphics device stopped working. " + error + "\n" + where).c_str(), window);
    };

    bool running = true;
    bool first_layout = true;
    bool image_acquired = false; // a swapchain image waits for its frame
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
            guard_unsaved([&] {
                if (document_dirty || wrangle_has_draft()) {
                    // Discarded on purpose. An installed copy still keeps a recovery file.
                    installation.save_recovery(session.graph().to_json().dump(2), wrangle_has_draft() ? wrangle_editor.text() : std::string{});
                }
                running = false;
            });
            if (!running) break;
        }

        worker.poll();
        if (!worker.busy()) {
            if (needs_cook || (needs_preview && last_cook.ok)) launch_scene();
            else if (!exports.empty()) launch_export();
            else if (live_link.is_running()) live_link.poll(&session); // may cook the graph of the session
        }
        if (device->lost()) {
            gpu_is_gone("The driver reported a lost device.");
            break;
        }

        if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) {
            SDL_Delay(16);
            continue;
        }

        int cur_w = 0, cur_h = 0;
        SDL_GetWindowSizeInPixels(window, &cur_w, &cur_h);
        if (cur_w > 0 && cur_h > 0 && (rebuild_swapchain || wd.Width != cur_w || wd.Height != cur_h)) {
            std::unique_lock volk(sx::gpu::volk_mutex(), std::try_to_lock);
            if (!volk) {
                SDL_Delay(2);
                continue;
            }
            std::lock_guard queue(device->queue_mutex());
            ImGui_ImplVulkan_SetMinImageCount(2);
            ImGui_ImplVulkanH_CreateOrResizeWindow(
                session.gpu().instance(), session.gpu().physical_device(), session.gpu().device(),
                &wd, session.gpu().graphics_queue_family(), nullptr, cur_w, cur_h, 2, 0);
            wd.FrameIndex = 0;
            rebuild_swapchain = false;
            image_acquired = false;
        }
        if (wd.Swapchain == VK_NULL_HANDLE) {
            SDL_Delay(16);
            continue;
        }
        if (!image_acquired) {
            const VkSemaphore semaphore = wd.FrameSemaphores[wd.SemaphoreIndex].ImageAcquiredSemaphore;
            const VkResult acquired = acquire_next_image(device->device, wd.Swapchain, UINT64_MAX, semaphore, VK_NULL_HANDLE, &wd.FrameIndex);
            if (acquired == VK_ERROR_OUT_OF_DATE_KHR) {
                rebuild_swapchain = true;
                continue;
            }
            std::string error;
            if (acquired != VK_SUBOPTIMAL_KHR && !device->check(acquired, "vkAcquireNextImageKHR", &error)) {
                gpu_is_gone(error);
                break;
            }
            rebuild_swapchain = acquired == VK_SUBOPTIMAL_KHR; // after this frame
            image_acquired = true;
        }

        // Cyveyl borrows the Vulkan entry points that Dear ImGui uses. While it works (for long seconds the first time)
        // the window keeps its last frame and still answers the system.
        std::unique_lock volk(sx::gpu::volk_mutex(), std::try_to_lock);
        if (!volk) {
            SDL_Delay(2);
            continue;
        }
        {
            std::lock_guard queue(device->queue_mutex());
            ImGui_ImplVulkan_NewFrame();
        }
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();
        // Once the panel has its size: a terminal cuts its lines when it shrinks.
        if (ImGui::GetFrameCount() == 4) {
            copilot_term.feed("\x1b[36mSeedxel AI Copilot & MCP Console ready.\x1b[0m Type 'help' or click a quick action.\r\n");
        }

        // One history entry per finished edit: a slider drag, a brush stroke or a text field.
        if (history_pending && !ImGui::IsAnyItemActive()) record_history();

        if (io.KeyCtrl && !io.WantTextInput && !ImGui::IsAnyItemActive()) {
            // The code editor has its own undo.
            if (!wrangle_focused && ImGui::IsKeyPressed(ImGuiKey_Z, false)) step_history(io.KeyShift);
            if (!wrangle_focused && ImGui::IsKeyPressed(ImGuiKey_Y, false)) step_history(true);
        }
        if (io.KeyCtrl && !io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_S, false)) save_or_ask();
        if (wind_strength_3d > 0.0f && animate_wind && view_3d) {
            wind_time_3d += io.DeltaTime;
            needs_preview = true;
        }

        const ImGuiID dock = ImGui::DockSpaceOverViewport(0, ImGui::GetMainViewport());
        if (std::exchange(first_layout, false) && !ImGui::FindWindowSettingsByID(ImHashStr("Inspector"))) default_layout(dock);

        if (ImGui::IsKeyPressed(ImGuiKey_F1, false)) status_message = open_manual(false);
        if (ImGui::BeginMainMenuBar()) {
            if (ImGui::BeginMenu("File")) {
                if (ImGui::MenuItem("Open Graph (.sxg)...")) guard_unsaved([&] { show_picker(false); });
                if (ImGui::MenuItem("Save", "Ctrl+S")) save_or_ask();
                if (ImGui::MenuItem("Save Graph (.sxg)...")) show_picker(true);
                ImGui::Separator();
                if (ImGui::MenuItem("Undo", "Ctrl+Z", false, history.can_undo())) step_history(false);
                if (ImGui::MenuItem("Redo", "Ctrl+Y", false, history.can_redo())) step_history(true);
                ImGui::EndMenu();
            }
            if (ImGui::BeginMenu("Graph")) {
                if (ImGui::MenuItem("Load Unified World Showcase (Terrain + Rivers + City CGA + Forest)")) {
                    session.create_unified_world_demo_graph();
                    view_3d = true;
                    new_document();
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
                    new_document();
                }
                if (ImGui::MenuItem("Load Full City A-to-Z Demo (km -> cm)")) {
                    session.create_city_demo_graph();
                    new_document();
                }
                if (ImGui::MenuItem("Load 3D SDF Cliff Arch & Cave Demo")) {
                    session.create_sdf_demo_graph();
                    view_3d = true;
                    new_document();
                }
                if (ImGui::MenuItem("Load Macro World Demo (Terrain + Roads + Foliage)")) {
                    session.create_world_demo_graph();
                    new_document();
                }
                if (ImGui::MenuItem("Reset Terrain Demo Graph")) {
                    session.create_demo_graph();
                    new_document();
                }
                if (ImGui::BeginMenu("Add Node")) {
                    for (const auto* def : session.registry().list()) {
                        if (ImGui::MenuItem(def->type.c_str())) {
                            session.graph().add_node(def->type, session.registry(), {}, 200.0f, 220.0f);
                            edited();
                        }
                    }
                    ImGui::EndMenu();
                }
                if (ImGui::MenuItem("Cook Now")) {
                    needs_cook = true;
                }
                if (ImGui::MenuItem("Export Preview PNG (seedxel_studio_preview.png)")) {
                    exports.push_back([layer = view_3d ? 0u : viz_mode](const sx::GeometryContainer& geo, const sx::graph::EvalContext& ctx) -> std::string {
                        uint32_t pw = 0, ph = 0;
                        std::vector<uint8_t> rgba;
                        std::string err;
                        if (sx::graph::render_geometry_preview_rgba8(geo, ctx, pw, ph, rgba, nullptr, nullptr, &err, layer) &&
                            sx::write_png_rgba8("seedxel_studio_preview.png", pw, ph, rgba.data(), &err)) {
                            return "Saved seedxel_studio_preview.png";
                        }
                        return "Export failed: " + err;
                    });
                }
                if (ImGui::MenuItem("Export EXR 32-bit (Shaderixel -> seedxel_height.exr)")) {
                    exports.push_back([](const sx::GeometryContainer& geo, const sx::graph::EvalContext& ctx) -> std::string {
                        if (!geo.heightfield) return "EXR export failed: the output has no terrain";
                        std::string err;
                        const auto col = sx::graph::resolve_heightfield_cpu(*geo.heightfield, "height", ctx, nullptr, &err);
                        if (col && sx::io::write_exr_f32("seedxel_height.exr", geo.heightfield->width, geo.heightfield->height, col->data(), &err)) {
                            return "Saved seedxel_height.exr (32-bit float for Shaderixel)";
                        }
                        return "EXR export failed: " + err;
                    });
                }
                if (ImGui::MenuItem("Export GLB 2.0 (MeshShade -> seedxel_terrain.glb)")) {
                    exports.push_back([](const sx::GeometryContainer& geo, const sx::graph::EvalContext& ctx) -> std::string {
                        if (!geo.heightfield) return "GLB export failed: the output has no terrain";
                        std::string err;
                        const auto col = sx::graph::resolve_heightfield_cpu(*geo.heightfield, "height", ctx, nullptr, &err);
                        const auto mesh = col ? sx::io::heightfield_to_polymesh(*geo.heightfield, *col, 2) : nullptr;
                        if (mesh && sx::io::write_mesh_glb("seedxel_terrain.glb", *mesh, &err)) {
                            return "Saved seedxel_terrain.glb (" + std::to_string(mesh->triangle_count()) + " tris for MeshShade)";
                        }
                        return "GLB export failed: " + err;
                    });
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
            ImGui::Text("GPU: %s | %s%s", session.gpu().info().device_name.c_str(), worker.busy() ? "Working... | " : "", status_message.c_str());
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
            for (const auto& l : session.graph().links()) {
                ui_links.push_back({
                    sx::studio::make_link_id(l.to_node, l.to_port),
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
                edited(false);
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
                edited(false);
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
                        edited();
                    } else {
                        status_message = cerr;
                    }
                }
            }
            if (res.linkRemoved && sx::studio::remove_link(session.graph(), res.removeLink)) edited();
            for (auto link : res.removeLinks) {
                if (sx::studio::remove_link(session.graph(), link)) edited();
            }
            for (auto del_id : res.removeNodes) {
                session.graph().remove_node(static_cast<sx::graph::NodeId>(del_id));
                wrangle_drafts.erase(static_cast<sx::graph::NodeId>(del_id));
                edited();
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
                    exports.push_back([](const sx::GeometryContainer& geo, const sx::graph::EvalContext& ctx) -> std::string {
                        std::size_t gv = 0, gt = 0;
                        std::string gerr;
                        if (sx::viewport::Vulkan3DRenderer::export_scene_glb(geo, ctx, "seedxel_studio_scene.glb", 2u, &gv, &gt, &gerr)) {
                            return "Exported AAA 3D Scene -> seedxel_studio_scene.glb (" + std::to_string(gt) + " tris)";
                        }
                        return "GLB export failed: " + gerr;
                    });
                }
                ImGui::SetNextItemWidth(130.0f);
                if (ImGui::BeginCombo("Tool", kTools[tool_3d_mode].label)) {
                    for (int i = 0; i <= kRoadTool; ++i) {
                        if (ImGui::Selectable(kTools[i].label, i == tool_3d_mode)) tool_3d_mode = i;
                    }
                    ImGui::EndCombo();
                }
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
                ImGui::SetNextItemWidth(110.0f);
                if (ImGui::SliderFloat("Section (m)", &section_height_3d, 0.0f, 80.0f, section_height_3d > 0.0f ? "%.1f" : "off")) {
                    needs_preview = true;
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Hides everything above this height, counted from the ground floor of the building nearest to the middle of the view, and shows the rooms inside the buildings");
                ImGui::SameLine();
                ImGui::SetNextItemWidth(80.0f);
                if (ImGui::SliderFloat("Wind", &wind_strength_3d, 0.0f, 2.0f, "%.2f")) needs_preview = true;
                if (wind_strength_3d > 0.0f) {
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(80.0f);
                    if (ImGui::SliderFloat("Direction", &wind_direction_3d, 0.0f, 360.0f, "%.0f deg")) needs_preview = true;
                    ImGui::SameLine();
                    ImGui::Checkbox("Animate", &animate_wind);
                }
                ImGui::SameLine();
                ImGui::TextDisabled(tool_3d_mode == 0 ? "(Right-drag: orbit, Middle-drag: move, Scroll: zoom)" : "(Left-drag on the terrain to edit)");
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
            const auto& picture = slots[front];
            if (picture.descriptor != VK_NULL_HANDLE) {
                const ImVec2 avail = ImGui::GetContentRegionAvail();
                const float aspect = picture.height > 0 ? static_cast<float>(picture.width) / static_cast<float>(picture.height) : 1.0f;
                float draw_w = std::max(64.0f, avail.x);
                float draw_h = draw_w / aspect;
                if (draw_h > avail.y) {
                    draw_h = std::max(64.0f, avail.y);
                    draw_w = draw_h * aspect;
                }
                const ImVec2 img_min = ImGui::GetCursorScreenPos();
                const ImVec2 img_max(img_min.x + draw_w, img_min.y + draw_h);
                // A button, so that dragging paints or orbits instead of moving the window.
                ImGui::InvisibleButton("picture", ImVec2(draw_w, draw_h), ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
                ImGui::GetWindowDrawList()->AddImage(reinterpret_cast<ImTextureID>(picture.descriptor), img_min, img_max);
                if (!view_3d && brush_paint_mode && ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    const ImVec2 mp = ImGui::GetIO().MousePos;
                    const float u = std::clamp((mp.x - img_min.x) / std::max(1.0f, draw_w), 0.0f, 1.0f);
                    const float v = std::clamp((mp.y - img_min.y) / std::max(1.0f, draw_h), 0.0f, 1.0f);
                    // Non-destructive strokes, kept by an override.paint_mask node after the output.
                    const auto id = sx::studio::ensure_edit_node(session.graph(), session.registry(), "override.paint_mask", "ArtistSculpt");
                    if (sx::studio::append_to_json_list(session.graph(), id, "strokes_json",
                                                        {{"u", u}, {"v", v}, {"radius", brush_radius}, {"value", 1.0f}, {"height_delta", brush_height_delta}})) {
                        edited();
                    }
                }
                const bool hovered = ImGui::IsItemHovered(), held = ImGui::IsItemActive();
                if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) last_stroke.reset();
                if (view_3d && tool_3d_mode > 0 && (hovered || held)) {
                    const auto basis = sx::studio::camera_basis(camera3d);
                    const auto to_screen = [&](const sx::Vec3f& p) -> std::optional<ImVec2> {
                        const auto uv = sx::studio::project(basis, p, aspect);
                        if (!uv) return std::nullopt;
                        return ImVec2(img_min.x + uv->x * draw_w, img_min.y + uv->y * draw_h);
                    };
                    const auto ring = [&](float x, float z, float radius, ImU32 color, float thickness) {
                        std::vector<ImVec2> line;
                        for (int i = 0; i <= 40; ++i) {
                            const float a = static_cast<float>(i) * 6.2831853f / 40.0f;
                            const float px = std::clamp(x + std::cos(a) * radius, 0.0f, terrain_heights.size_x);
                            const float pz = std::clamp(z + std::sin(a) * radius, 0.0f, terrain_heights.size_z);
                            if (const auto s = to_screen({px, terrain_heights.at(px, pz) + 0.5f, pz})) line.push_back(*s);
                        }
                        ImGui::GetWindowDrawList()->AddPolyline(line.data(), static_cast<int>(line.size()), color, 0, thickness);
                    };
                    const ImVec2 mp = io.MousePos;
                    const auto ray = sx::studio::pixel_ray(basis, (mp.x - img_min.x) / draw_w, (mp.y - img_min.y) / draw_h, aspect);
                    const auto hit = sx::studio::pick_terrain(terrain_heights, ray);
                    ImGui::PushClipRect(img_min, img_max, true);
                    if (tool_3d_mode != kRoadTool && !terrain_heights.empty()) {
                        const auto* output = session.graph().find_node(session.graph().output_node());
                        const std::string text = output && output->type == "edit.paint_zone_mask" ? sx::graph::param_str(*output, "strokes_json", "[]") : "[]";
                        if (text != paint_text) {
                            paint_text = text;
                            paint_strokes = nlohmann::json::parse(text, nullptr, false);
                            if (!paint_strokes.is_array()) paint_strokes = nlohmann::json::array();
                        }
                        const std::size_t first = paint_strokes.size() > 300 ? paint_strokes.size() - 300 : 0;
                        for (std::size_t i = first; i < paint_strokes.size(); ++i) {
                            const auto& s = paint_strokes[i];
                            const auto number = [&](const char* key) { return s.is_object() && s.contains(key) && s[key].is_number() ? s[key].get<float>() : 0.0f; };
                            const std::string zone = s.is_object() && s.contains("zone") && s["zone"].is_string() ? s["zone"].get<std::string>() : std::string{};
                            ring(number("x"), number("z"), number("radius"), (zone_color(zone) & 0x00FFFFFFu) | 0x90000000u, 1.5f);
                        }
                    }
                    if (hit) ring(hit->x, hit->z, tool_3d_mode == kRoadTool ? 4.0f : tool_3d_radius, kTools[tool_3d_mode].color, 2.5f);
                    ImGui::PopClipRect();

                    if (hit && held && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                        const float wx = std::clamp(hit->x, 12.0f, std::max(12.0f, terrain_heights.size_x - 12.0f));
                        const float wz = std::clamp(hit->z, 12.0f, std::max(12.0f, terrain_heights.size_z - 12.0f));
                        if (tool_3d_mode == kRoadTool) {
                            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                                const auto id = sx::studio::ensure_edit_node(session.graph(), session.registry(), "edit.draw_road_spline", "UserRoadSpline");
                                if (sx::studio::append_to_json_list(session.graph(), id, "points_json", {{"x", wx}, {"z", wz}})) edited();
                            }
                        } else if (!last_stroke || std::hypot(wx - last_stroke->x, wz - last_stroke->z) > tool_3d_radius * 0.4f) {
                            const auto id = sx::studio::ensure_edit_node(session.graph(), session.registry(), "edit.paint_zone_mask", "ZoneBrushEdit");
                            if (sx::studio::append_to_json_list(session.graph(), id, "strokes_json",
                                                                {{"x", wx}, {"z", wz}, {"radius", tool_3d_radius},
                                                                 {"zone", kTools[tool_3d_mode].zone}, {"strength", tool_3d_strength}})) {
                                last_stroke = sx::Vec3f{wx, 0.0f, wz};
                                edited();
                            }
                        }
                    }
                }
                if (view_3d && held && ImGui::IsMouseDragging(ImGuiMouseButton_Right)) {
                    const ImVec2 d = io.MouseDelta;
                    camera3d.yaw_rad -= d.x * 0.008f;
                    camera3d.pitch_rad = std::clamp(camera3d.pitch_rad + d.y * 0.008f, 0.08f, 1.48f);
                    needs_preview = true;
                }
                if (view_3d && held && ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
                    // The ground follows the pointer.
                    const auto basis = sx::studio::camera_basis(camera3d);
                    const float metres = 2.0f * camera3d.distance * std::tan(camera3d.fov_deg * 0.00872665f) / draw_h;
                    const float flat = std::max(1e-3f, std::hypot(basis.forward.x, basis.forward.z));
                    const float across = -io.MouseDelta.x * metres, along = io.MouseDelta.y * metres / std::max(0.2f, std::sin(camera3d.pitch_rad));
                    auto& target = camera3d.target;
                    target.x += basis.right.x * across + basis.forward.x / flat * along;
                    target.z += basis.right.z * across + basis.forward.z / flat * along;
                    if (!terrain_heights.empty()) {
                        target.x = std::clamp(target.x, 0.0f, terrain_heights.size_x);
                        target.z = std::clamp(target.z, 0.0f, terrain_heights.size_z);
                        target.y = terrain_heights.at(target.x, target.z);
                    }
                    needs_preview = true;
                }
                if (view_3d && hovered && std::abs(io.MouseWheel) > 1e-4f) {
                    camera3d.distance = std::clamp(camera3d.distance * (io.MouseWheel > 0.0f ? 0.88f : 1.14f), 5.0f, 5000.0f);
                    needs_preview = true;
                }
            } else {
                ImGui::TextUnformatted("No preview texture yet.");
            }
        }
        ImGui::End();

        if (ImGui::Begin("Paint")) {
            for (int i = 0; i <= kRoadTool; ++i) {
                if (i % 3 != 0) ImGui::SameLine(static_cast<float>(i % 3) * 120.0f);
                if (kTools[i].color != 0) {
                    ImGui::PushStyleColor(ImGuiCol_CheckMark, kTools[i].color);
                    ImGui::PushStyleColor(ImGuiCol_Text, kTools[i].color);
                }
                if (ImGui::RadioButton(kTools[i].label, tool_3d_mode == i)) tool_3d_mode = i;
                if (kTools[i].color != 0) ImGui::PopStyleColor(2);
            }
            ImGui::Separator();
            const bool brush = tool_3d_mode > 0 && tool_3d_mode != kRoadTool;
            ImGui::BeginDisabled(!brush);
            ImGui::SliderFloat("Radius (m)", &tool_3d_radius, 4.0f, 300.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Strength", &tool_3d_strength, 0.05f, 1.0f, "%.2f");
            ImGui::EndDisabled();
            const auto* output = session.graph().find_node(session.graph().output_node());
            const char* list = !output ? nullptr : output->type == "edit.paint_zone_mask" ? "strokes_json"
                                                 : output->type == "edit.draw_road_spline" ? "points_json" : nullptr;
            const std::size_t count = list ? sx::studio::json_list(session.graph(), output->id, list).size() : 0u;
            ImGui::Text("%zu %s", count, list && *list == 'p' ? "road points" : "strokes");
            ImGui::BeginDisabled(count == 0);
            if (ImGui::Button("Remove last") && sx::studio::pop_from_json_list(session.graph(), output->id, list, 1)) edited();
            ImGui::SameLine();
            if (ImGui::Button("Clear") && sx::studio::pop_from_json_list(session.graph(), output->id, list, count)) edited();
            ImGui::EndDisabled();
            if (!view_3d) ImGui::TextDisabled("Enable 3D Perspective to paint.");
            else if (terrain_heights.empty()) ImGui::TextDisabled("The output has no terrain to paint on.");
        }
        ImGui::End();

        if (ImGui::Begin("Destruction Timeline")) {
            if (timeline_frames < 2) {
                ImGui::TextDisabled("The output has no baked destruction (add physics.fracture_and_destroy).");
            } else {
                const auto& destruction = *last_cook.output.destruction;
                const float dt = destruction.dt > 0.0f ? destruction.dt : 1.0f / 60.0f;
                const int last = static_cast<int>(timeline_frames) - 1;
                const int before = timeline_frame;
                if (ImGui::Button(timeline_play ? "Pause" : "Play")) {
                    timeline_play = !timeline_play;
                    if (timeline_play && timeline_frame == last) timeline_frame = 0;
                    timeline_time = static_cast<float>(timeline_frame) * dt;
                }
                ImGui::SameLine();
                if (ImGui::Button("|<")) { timeline_frame = 0; timeline_play = false; }
                ImGui::SameLine();
                if (ImGui::Button("<")) { timeline_frame = std::max(0, timeline_frame - 1); timeline_play = false; }
                ImGui::SameLine();
                if (ImGui::Button(">")) { timeline_frame = std::min(last, timeline_frame + 1); timeline_play = false; }
                ImGui::SameLine();
                if (ImGui::Button(">|")) { timeline_frame = last; timeline_play = false; }
                ImGui::SameLine();
                ImGui::Checkbox("Loop", &timeline_loop);
                ImGui::SameLine();
                ImGui::SetNextItemWidth(90.0f);
                ImGui::SliderFloat("Speed", &timeline_speed, 0.1f, 2.0f, "%.1fx");
                ImGui::SetNextItemWidth(-1.0f);
                if (ImGui::SliderInt("##frame", &timeline_frame, 0, last, "frame %d")) timeline_play = false;
                timeline_frame = std::clamp(timeline_frame, 0, last);
                if (timeline_play) {
                    timeline_time += io.DeltaTime * timeline_speed;
                    if (timeline_time > static_cast<float>(last) * dt) {
                        timeline_play = timeline_loop;
                        timeline_time = timeline_loop ? 0.0f : static_cast<float>(last) * dt;
                    }
                    timeline_frame = std::clamp(static_cast<int>(timeline_time / dt), 0, last);
                }
                ImGui::Text("%.2f s / %.2f s | %zu pieces | %zu events", static_cast<double>(timeline_frame) * dt,
                            static_cast<double>(last) * dt, destruction.pieces.size(), destruction.events.size());
                if (timeline_frame != before) needs_preview = true;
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
                    edited();
                }
                for (const auto& link : std::vector(session.graph().links())) {
                    if (link.to_node != node->id) continue;
                    ImGui::PushID(static_cast<int>(link.to_port));
                    ImGui::Text("in%u <- #%llu", link.to_port, static_cast<unsigned long long>(link.from_node));
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Disconnect") && session.graph().disconnect(link.to_node, link.to_port)) edited();
                    ImGui::PopID();
                }
                ImGui::Separator();
                ImGui::PushID(static_cast<int>(node->id));

                for (auto& [pname, pval] : node->params) {
                    if (auto* iv = std::get_if<int64_t>(&pval)) {
                        if (ImGui::DragScalar(pname.c_str(), ImGuiDataType_S64, iv, 0.2f)) edited();
                    } else if (auto* dv = std::get_if<double>(&pval)) {
                        if (ImGui::DragScalar(pname.c_str(), ImGuiDataType_Double, dv, std::max(0.05f, static_cast<float>(std::abs(*dv)) * 0.002f), nullptr, nullptr, "%.6g")) edited();
                    } else if (auto* bv = std::get_if<bool>(&pval)) {
                        if (ImGui::Checkbox(pname.c_str(), bv)) edited();
                    } else if (auto* sv = std::get_if<std::string>(&pval)) {
                        // Half-typed text is not worth a cook: it starts when the field is left.
                        if (input_text(pname.c_str(), *sv, sv->find('\n') != std::string::npos || pname == "code")) edited(false);
                        if (ImGui::IsItemDeactivatedAfterEdit()) edited();
                    }
                }
                ImGui::PopID();
            }
        }
        ImGui::End();

        // 4. Wrangle Code Editor (CyUI::CodeEditor for Slang GPU & Python Wrangle)
        wrangle_focused = false;
        if (ImGui::Begin("Wrangle Code Editor (Slang / Python)")) {
            wrangle_focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows);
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
                edited();
            }
            ImGui::SameLine();
            if (ImGui::Button("+ Add Python Wrangle")) {
                const auto cur_out = session.graph().output_node();
                const auto nw = session.graph().add_node("python.wrangle", session.registry(), "PythonWrangle", 980.0f, 240.0f);
                if (cur_out != 0) session.graph().connect(cur_out, 0, nw, 0);
                session.graph().set_output_node(nw);
                node_state.selection = {static_cast<cyui::ItemId>(nw)};
                edited();
            }

            if (is_wrangle) {
                auto* code_str = std::get_if<std::string>(&sel_node->params.at("code"));
                // Another node, or the code of this one changed elsewhere (undo, inspector, console).
                if (code_str && (wrangle_loaded_node != sel_node->id || *code_str != wrangle_base)) {
                    if (wrangle_loaded_node != sel_node->id) store_wrangle_draft();
                    else wrangle_drafts.erase(sel_node->id);
                    wrangle_editor.setLanguageForPath(sel_node->type == "python.wrangle" ? "wrangle.py" : "wrangle.hlsl");
                    wrangle_editor.setText(*code_str, true);
                    wrangle_loaded_node = sel_node->id;
                    wrangle_base = *code_str;
                    wrangle_base_text = wrangle_editor.text();
                    if (const auto draft = wrangle_drafts.find(sel_node->id); draft != wrangle_drafts.end()) {
                        wrangle_editor.setText(draft->second);
                        wrangle_drafts.erase(draft);
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Apply & Cook") && code_str) {
                    *code_str = wrangle_base = wrangle_base_text = wrangle_editor.text();
                    edited();
                }
                if (wrangle_editor.text() != wrangle_base_text) {
                    ImGui::SameLine();
                    ImGui::TextDisabled("(not applied)");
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
                new_document();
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
                    show_file_picker = false;
                    if (!file_picker_save_mode) open_document(chosen);
                    else if (save_document(chosen) && after_save) std::exchange(after_save, nullptr)();
                }
                if (!show_file_picker) after_save = nullptr;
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
            const bool enter = ImGui::InputText("##copilot_cmd", copilot_input.data(), copilot_input.capacity() + 1,
                                                ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackResize,
                                                grow_string, &copilot_input);
            ImGui::SameLine();
            if (ImGui::Button("Run") || enter) {
                run_copilot(copilot_input);
                copilot_input.clear();
            }
            ImGui::Separator();
            cyui::TerminalOptions topts;
            topts.interactive = false;
            cyui::terminalView("seedxel_copilot_term", copilot_term, copilot_term_state, ImGui::GetContentRegionAvail(), topts);
        }
        ImGui::End();

        if (std::exchange(open_unsaved_prompt, false)) ImGui::OpenPopup("Unsaved changes");
        ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal("Unsaved changes", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted("The graph has changes that are not saved.");
            if (wrangle_has_draft()) ImGui::TextUnformatted("The wrangle editor holds code that is not applied. Saving applies it.");
            ImGui::Separator();
            if (ImGui::Button("Save")) {
                ImGui::CloseCurrentPopup();
                after_save = std::exchange(after_prompt, nullptr);
                save_or_ask();
            }
            ImGui::SameLine();
            if (ImGui::Button("Do not save")) {
                ImGui::CloseCurrentPopup();
                if (after_prompt) std::exchange(after_prompt, nullptr)();
            }
            ImGui::SameLine();
            if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
                ImGui::CloseCurrentPopup();
                after_prompt = nullptr;
            }
            ImGui::EndPopup();
        }

        ImGui::Render();
        ImDrawData* draw_data = ImGui::GetDrawData();

        // Render the frame into the acquired swapchain image
        const auto& vk = device->vk;
        VkSemaphore acquired_semaphore = wd.FrameSemaphores[wd.SemaphoreIndex].ImageAcquiredSemaphore;
        VkSemaphore render_complete = wd.FrameSemaphores[wd.SemaphoreIndex].RenderCompleteSemaphore;
        ImGui_ImplVulkanH_Frame* fd = &wd.Frames[wd.FrameIndex];
        std::string gpu_error;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        bool frame_ok = device->check(vk.vkWaitForFences(device->device, 1, &fd->Fence, VK_TRUE, UINT64_MAX), "vkWaitForFences", &gpu_error) &&
                        device->check(vk.vkResetFences(device->device, 1, &fd->Fence), "vkResetFences", &gpu_error) &&
                        device->check(vk.vkResetCommandPool(device->device, fd->CommandPool, 0), "vkResetCommandPool", &gpu_error) &&
                        device->check(vk.vkBeginCommandBuffer(fd->CommandBuffer, &bi), "vkBeginCommandBuffer", &gpu_error);
        if (frame_ok) {
            VkClearValue clear{};
            clear.color = {{0.10f, 0.11f, 0.13f, 1.0f}};
            VkRenderPassBeginInfo rpbi{};
            rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass = wd.RenderPass;
            rpbi.framebuffer = fd->Framebuffer;
            rpbi.renderArea.extent = {static_cast<uint32_t>(wd.Width), static_cast<uint32_t>(wd.Height)};
            rpbi.clearValueCount = 1;
            rpbi.pClearValues = &clear;
            vk.vkCmdBeginRenderPass(fd->CommandBuffer, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            {
                // Dear ImGui may also create and upload its font textures here.
                std::lock_guard queue(device->queue_mutex());
                ImGui_ImplVulkan_RenderDrawData(draw_data, fd->CommandBuffer);
            }
            volk.unlock();
            vk.vkCmdEndRenderPass(fd->CommandBuffer);
            frame_ok = device->check(vk.vkEndCommandBuffer(fd->CommandBuffer), "vkEndCommandBuffer", &gpu_error) &&
                       device->check(g_imgui_error, "Dear ImGui rendering", &gpu_error);
        }
        VkResult presented = VK_SUCCESS;
        if (frame_ok) {
            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &acquired_semaphore;
            si.pWaitDstStageMask = &wait_stage;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &fd->CommandBuffer;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &render_complete;
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &render_complete;
            pi.swapchainCount = 1;
            pi.pSwapchains = &wd.Swapchain;
            pi.pImageIndices = &wd.FrameIndex;
            std::lock_guard queue(device->queue_mutex());
            frame_ok = device->check(vk.vkQueueSubmit(device->queue, 1, &si, fd->Fence), "vkQueueSubmit", &gpu_error);
            if (frame_ok) presented = queue_present(device->queue, &pi);
        }
        if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR) {
            rebuild_swapchain = true;
        } else if (frame_ok) {
            frame_ok = device->check(presented, "vkQueuePresentKHR", &gpu_error);
        }
        if (!frame_ok) {
            gpu_is_gone(gpu_error);
            break;
        }
        image_acquired = false;
        if (presented == VK_SUCCESS && last_cook.ok) {
            installation.first_frame();
            if (request_update && !installation.busy()) {
                request_update = false;
                installation.open_updates();
            }
        }
        wd.SemaphoreIndex = (wd.SemaphoreIndex + 1) % wd.SemaphoreCount;
    }

    SDL_HideWindow(window);
    worker.wait();
    {
        std::lock_guard queue(device->queue_mutex());
        device->vk.vkDeviceWaitIdle(device->device);
    }
    for (auto& slot : slots) slot.destroy(*device);
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    ImGui_ImplVulkanH_DestroyWindow(session.gpu().instance(), session.gpu().device(), &wd, nullptr);
    SDL_DestroyWindow(window);
    return 0;
}
