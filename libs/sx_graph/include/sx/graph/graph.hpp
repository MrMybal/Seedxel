#pragma once

#include "sx/core/geometry.hpp"
#include "sx/core/hash.hpp"
#include "sx/gpu/slang_compiler.hpp"
#include "sx/gpu/vulkan_context.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace sx::graph {

using NodeId = uint64_t;
using ParamValue = std::variant<int64_t, double, bool, std::string>;

struct ParamSpec {
    std::string name;
    std::string label;
    std::string description;
    ParamValue default_value;
};

struct NodeInstance {
    NodeId id = 0;
    std::string type;
    std::string name;
    float pos_x = 0.0f;
    float pos_y = 0.0f;
    std::map<std::string, ParamValue> params;
};

struct Link {
    NodeId from_node = 0;
    uint32_t from_port = 0;
    NodeId to_node = 0;
    uint32_t to_port = 0;
};

struct NodeExecProfile {
    NodeId node_id = 0;
    std::string node_type;
    bool cache_hit = false;
    bool used_gpu = false;
    double total_ms = 0.0;
    double gpu_ms = 0.0;
    uint64_t pcie_upload_bytes = 0;
    uint64_t pcie_download_bytes = 0;
    Hash128 content_hash;
};

struct EvalContext {
    const gpu::VulkanContext* gpu = nullptr;
    const gpu::SlangCompiler* slang = nullptr;
    bool allow_cpu_fallback = true;
};

struct OpResult {
    bool ok = false;
    GeometryContainer output;
    bool used_gpu = false;
    double gpu_ms = 0.0;
    uint64_t pcie_upload_bytes = 0;
    uint64_t pcie_download_bytes = 0;
    std::string error;
};

using OpExecuteFn = std::function<OpResult(const NodeInstance&,
                                           const std::vector<GeometryContainer>&,
                                           const EvalContext&)>;
using OpDynamicHashFn = std::function<std::string(const NodeInstance&)>;

struct OperatorDef {
    std::string type;
    std::string category;
    std::string description;
    uint32_t input_count = 0;
    uint32_t output_count = 1;
    std::vector<ParamSpec> params;
    OpExecuteFn execute;
    OpDynamicHashFn dynamic_hash; // Optional external state token (e.g. file mtime for hot-reload!)
};

class OperatorRegistry {
public:
    void register_op(OperatorDef def);
    const OperatorDef* find(const std::string& type) const;
    std::vector<const OperatorDef*> list() const;

    static OperatorRegistry create_default();

private:
    std::map<std::string, OperatorDef> ops_;
};

struct CookReport {
    bool ok = false;
    NodeId target_node = 0;
    GeometryContainer output;
    std::vector<NodeExecProfile> profiles;
    double total_ms = 0.0;
    uint64_t total_pcie_upload_bytes = 0;
    uint64_t total_pcie_download_bytes = 0;
    std::string error;
};

class Graph {
public:
    NodeId add_node(const std::string& type,
                    const OperatorRegistry& registry,
                    std::string name = {},
                    float pos_x = 0.0f,
                    float pos_y = 0.0f);
    bool remove_node(NodeId id);
    bool connect(NodeId from_node, uint32_t from_port, NodeId to_node, uint32_t to_port, std::string* error_out = nullptr);
    bool disconnect(NodeId to_node, uint32_t to_port);
    bool set_param(NodeId id, const std::string& param_name, ParamValue value);

    NodeInstance* find_node(NodeId id);
    const NodeInstance* find_node(NodeId id) const;
    const std::map<NodeId, NodeInstance>& nodes() const { return nodes_; }
    const std::vector<Link>& links() const { return links_; }
    NodeId output_node() const { return output_node_; }
    void set_output_node(NodeId id) { output_node_ = id; }

    void clear_cache();
    CookReport cook(NodeId target_node, const OperatorRegistry& registry, const EvalContext& ctx);
    CookReport cook_output(const OperatorRegistry& registry, const EvalContext& ctx);

    // Compact, deterministic JSON representation (git-diffable and LLM-friendly).
    nlohmann::json to_json() const;
    static bool from_json(const nlohmann::json& j,
                          const OperatorRegistry& registry,
                          Graph& out_graph,
                          std::string* error_out = nullptr);

private:
    struct CacheEntry {
        Hash128 hash;
        GeometryContainer output;
        bool used_gpu = false;
    };

    bool topological_order(NodeId target, std::vector<NodeId>& out_order, std::string* error_out) const;
    Hash128 compute_node_hash(const NodeInstance& node,
                              const OperatorDef& def,
                              const std::vector<Hash128>& input_hashes) const;

    NodeId next_id_ = 1;
    NodeId output_node_ = 0;
    std::map<NodeId, NodeInstance> nodes_;
    std::vector<Link> links_;
    std::unordered_map<NodeId, CacheEntry> cache_;
};

// Non-destructive JSON-snapshot Undo/Redo stack for Graph edits (Studio & MCP).
class GraphHistory {
public:
    void reset(const Graph& initial_state);
    void push(const Graph& state);
    bool can_undo() const { return cursor_ > 0; }
    bool can_redo() const { return cursor_ + 1 < states_.size(); }
    bool undo(Graph& target, const OperatorRegistry& registry, std::string* error_out = nullptr);
    bool redo(Graph& target, const OperatorRegistry& registry, std::string* error_out = nullptr);
    std::size_t size() const { return states_.size(); }
    std::size_t cursor() const { return cursor_; }

private:
    std::vector<nlohmann::json> states_;
    std::size_t cursor_ = 0;
    std::size_t max_entries_ = 128;
};

// Helper getters for typed node parameters.
int64_t param_i64(const NodeInstance& node, const std::string& name, int64_t fallback = 0);
double param_f64(const NodeInstance& node, const std::string& name, double fallback = 0.0);
bool param_bool(const NodeInstance& node, const std::string& name, bool fallback = false);
std::string param_str(const NodeInstance& node, const std::string& name, const std::string& fallback = {});

// Helper to ensure CPU mirror of a Heightfield layer (with optional Vulkan lazy readback).
FloatColumnPtr resolve_heightfield_cpu(const Heightfield& hf,
                                       const std::string& layer_name,
                                       const EvalContext& ctx,
                                       uint64_t* pcie_download_bytes_out = nullptr,
                                       std::string* error_out = nullptr);

// Preview visualization modes: 0=shaded, 1=height, 2=slope, 3=flow, 4=curvature.
bool render_geometry_preview_rgba8(const GeometryContainer& geo,
                                   const EvalContext& ctx,
                                   uint32_t& out_width,
                                   uint32_t& out_height,
                                   std::vector<uint8_t>& out_rgba8,
                                   bool* used_gpu_out = nullptr,
                                   double* gpu_ms_out = nullptr,
                                   std::string* error_out = nullptr,
                                   uint32_t viz_mode = 0);

} // namespace sx::graph
