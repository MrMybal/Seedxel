#pragma once

#include "sx/gpu/slang_compiler.hpp"
#include "sx/gpu/vulkan_context.hpp"
#include "sx/graph/graph.hpp"

#include "sx/mcp/live_link.hpp"

#include <cymcp/mcp.hpp>

#include <string>

namespace sx::mcp {

// Shared procedural session owning the GPU context, Slang compiler, operator registry, and active DAG.
// Exposed uniformly to seedxel-cli, CyMCPSDK (MCP server), Python, and Seedxel Studio.
class Session {
public:
    Session();

    bool init_gpu(const std::vector<const char*>& extra_instance_extensions = {},
                  bool enable_swapchain = false,
                  std::string* error_out = nullptr);

    void create_demo_graph();
    void create_world_demo_graph();
    void create_city_demo_graph();
    void create_sdf_demo_graph();
    void create_unified_world_demo_graph();

    // Natural-language / command copilot interpreter for Studio Terminal & CLI/MCP (FR + EN).
    std::string execute_copilot_command(const std::string& command, bool* out_graph_changed = nullptr);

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
    gpu::VulkanContext gpu_;
    gpu::SlangCompiler slang_;
    graph::OperatorRegistry registry_;
    graph::Graph graph_;
    LiveLinkServer live_link_;
    uint64_t revision_ = 0;
    cymcp::Registry operations_{cymcp::Policy::allow_all()};
};

nlohmann::json cook_report_to_json(const graph::CookReport& report);

} // namespace sx::mcp
