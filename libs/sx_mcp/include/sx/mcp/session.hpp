#pragma once

#include "sx/gpu/slang_compiler.hpp"
#include "sx/gpu/vulkan_context.hpp"
#include "sx/graph/graph.hpp"

#include "sx/mcp/live_link.hpp"

#include <cymcp/mcp.hpp>

#include <functional>
#include <mutex>
#include <set>
#include <string>

namespace sx::mcp {

// Shared procedural session owning the GPU context, Slang compiler, operator registry, and active DAG.
// Exposed uniformly to seedxel-cli, CyMCPSDK (MCP server), Python, and Seedxel Studio.
//
// Threads: the registered operations, cook() and the editing functions below lock the session themselves. A caller
// that goes through graph(), registry_mut() or gpu() while other threads use the session must hold lock().
class Session {
public:
    Session();
    ~Session();

    std::unique_lock<std::recursive_mutex> lock() const { return std::unique_lock(mutex_); }
    // Vulkan entry points are shared by every session of the process: GPU work is serialized across all of them.
    // Always taken after lock().
    static std::unique_lock<std::recursive_mutex> lock_gpu();

    bool init_gpu(const std::vector<const char*>& extra_instance_extensions = {},
                  bool enable_swapchain = false,
                  std::string* error_out = nullptr);

    // Postpones init_gpu() to the first cook or operation that uses the GPU.
    void enable_lazy_gpu() { lazy_gpu_ = true; }
    // True when the GPU can be used, after the postponed initialization if there is one.
    bool ensure_gpu();

    void create_demo_graph();
    void create_world_demo_graph();
    void create_city_demo_graph();
    void create_sdf_demo_graph();
    void create_unified_world_demo_graph();

    // Natural-language / command copilot interpreter for Studio Terminal & CLI/MCP (FR + EN).
    std::string execute_copilot_command(const std::string& command, bool* out_graph_changed = nullptr);

    // Graph editing with undo. Each function throws cymcp::Error, with the graph unchanged, when the request is invalid.
    graph::NodeId add_node(const std::string& type,
                           const std::string& name = {},
                           float pos_x = 0.0f,
                           float pos_y = 0.0f,
                           const nlohmann::json& params = nlohmann::json::object());
    void remove_node(graph::NodeId id);
    void connect(graph::NodeId from_node, uint32_t from_port, graph::NodeId to_node, uint32_t to_port);
    // Returns false when nothing was connected to that input.
    bool disconnect(graph::NodeId to_node, uint32_t to_port);
    void set_param(graph::NodeId id, const std::string& name, const nlohmann::json& value);
    void set_output_node(graph::NodeId id);
    void load_graph(const nlohmann::json& graph);
    // Runs `change`, which may edit graph() freely, as one step of the undo history.
    void edit(const std::function<void()>& change);
    // Return false when there is nothing to undo or redo.
    bool undo();
    bool redo();
    bool can_undo() const { return history_.can_undo(); }
    bool can_redo() const { return history_.can_redo(); }

    graph::Graph& graph() { return graph_; }
    const graph::Graph& graph() const { return graph_; }
    graph::OperatorRegistry& registry_mut() { return registry_; }
    const graph::OperatorRegistry& registry() const { return registry_; }
    gpu::VulkanContext& gpu() { return gpu_; }
    const gpu::VulkanContext& gpu() const { return gpu_; }
    gpu::SlangCompiler& slang() { return slang_; }
    const gpu::SlangCompiler& slang() const { return slang_; }

    graph::EvalContext eval_context() const;
    graph::CookReport cook(graph::NodeId target = 0);

    // The local SDK and stdio server share the same operation contracts and session state.
    cymcp::Registry& operations() { return operations_; }

    // Registers all Seedxel AI/MCP operations into a CyMCPSDK Registry.
    void register_mcp_operations(cymcp::Registry& out_registry);

private:
    void register_scene_data_operations(cymcp::Registry& out_registry);
    // Adds an operation whose handler holds lock().
    void add_operation(cymcp::Registry& out_registry, cymcp::Operation operation);
    graph::ParamValue checked_param(const graph::OperatorDef& def, const std::string& name, const nlohmann::json& value) const;
    const graph::NodeInstance& require_node(graph::NodeId id) const;
    bool cook_uses_gpu(graph::NodeId target) const;

    mutable std::recursive_mutex mutex_;
    gpu::VulkanContext gpu_;
    gpu::SlangCompiler slang_;
    graph::OperatorRegistry registry_;
    graph::Graph graph_;
    graph::GraphHistory history_;
    std::set<std::string> built_in_types_;
    bool lazy_gpu_ = false;
    LiveLinkServer live_link_;
    uint64_t revision_ = 0;
    cymcp::Registry operations_{cymcp::Policy::allow_all()};
};

// Always valid UTF-8, whatever an operator put in its messages.
nlohmann::json cook_report_to_json(const graph::CookReport& report);

// Buildings that are still standing.
std::size_t standing_building_count(const CityLayout& city);

} // namespace sx::mcp
