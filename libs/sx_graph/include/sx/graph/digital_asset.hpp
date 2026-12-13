#pragma once

#include "sx/graph/graph.hpp"

#include <string>
#include <vector>

namespace sx::graph {

struct ExposedParam {
    std::string asset_param;
    std::string label;
    std::string description;
    NodeId target_node = 0;
    std::string target_param;
    ParamValue default_value;
};

// Reusable Seedxel Digital Asset (.sxa) — Houdini HDA equivalent.
struct DigitalAsset {
    std::string name;
    std::string version = "1.0.0";
    std::string category = "DigitalAsset";
    std::string description;
    Graph internal_graph;
    std::vector<ExposedParam> exposed_params;
};

bool save_digital_asset(const std::string& path,
                        const DigitalAsset& asset,
                        std::string* error_out = nullptr);

bool load_digital_asset(const std::string& path,
                        const OperatorRegistry& registry,
                        DigitalAsset& out_asset,
                        std::string* error_out = nullptr);

// Registers the DigitalAsset into an OperatorRegistry under "asset.<name>" so it can be instantiated
// like any native node in Studio, CLI, Python, and MCP.
std::string register_digital_asset(OperatorRegistry& registry, DigitalAsset asset);

} // namespace sx::graph
