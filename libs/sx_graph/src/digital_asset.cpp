#include "sx/graph/digital_asset.hpp"

#include <filesystem>
#include <fstream>
#include <memory>

namespace sx::graph {

namespace {

nlohmann::json pval_to_json(const ParamValue& v) {
    return std::visit([](const auto& val) -> nlohmann::json { return val; }, v);
}

ParamValue json_to_pval(const nlohmann::json& j) {
    if (j.is_boolean()) return j.get<bool>();
    if (j.is_number_integer()) return j.get<int64_t>();
    if (j.is_number_float()) return j.get<double>();
    if (j.is_string()) return j.get<std::string>();
    return std::string{};
}

} // namespace

bool save_digital_asset(const std::string& path,
                        const DigitalAsset& asset,
                        std::string* error_out) {
    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    nlohmann::json params = nlohmann::json::array();
    for (const auto& ep : asset.exposed_params) {
        params.push_back({
            {"asset_param", ep.asset_param},
            {"label", ep.label},
            {"description", ep.description},
            {"target_node", ep.target_node},
            {"target_param", ep.target_param},
            {"default", pval_to_json(ep.default_value)},
        });
    }

    nlohmann::json j{
        {"schema", "seedxel.digital_asset.v1"},
        {"name", asset.name},
        {"version", asset.version},
        {"category", asset.category},
        {"description", asset.description},
        {"exposed_params", std::move(params)},
        {"graph", asset.internal_graph.to_json()},
    };

    std::ofstream out(path);
    if (!out) {
        if (error_out) *error_out = "Cannot write .sxa digital asset: " + path;
        return false;
    }
    out << j.dump(2) << '\n';
    return static_cast<bool>(out);
}

bool load_digital_asset(const std::string& path,
                        const OperatorRegistry& registry,
                        DigitalAsset& out_asset,
                        std::string* error_out) {
    std::ifstream in(path);
    if (!in) {
        if (error_out) *error_out = "Cannot open .sxa digital asset: " + path;
        return false;
    }

    nlohmann::json j;
    try {
        in >> j;
    } catch (const std::exception& e) {
        if (error_out) *error_out = std::string("Invalid .sxa JSON: ") + e.what();
        return false;
    }

    DigitalAsset a;
    a.name = j.at("name").get<std::string>();
    a.version = j.value("version", std::string("1.0.0"));
    a.category = j.value("category", std::string("DigitalAsset"));
    a.description = j.value("description", std::string{});

    if (!Graph::from_json(j.at("graph"), registry, a.internal_graph, error_out)) {
        return false;
    }

    if (j.contains("exposed_params") && j["exposed_params"].is_array()) {
        for (const auto& jp : j["exposed_params"]) {
            ExposedParam ep;
            ep.asset_param = jp.at("asset_param").get<std::string>();
            ep.label = jp.value("label", ep.asset_param);
            ep.description = jp.value("description", std::string{});
            ep.target_node = jp.at("target_node").get<NodeId>();
            ep.target_param = jp.at("target_param").get<std::string>();
            ep.default_value = json_to_pval(jp.at("default"));
            a.exposed_params.push_back(std::move(ep));
        }
    }

    out_asset = std::move(a);
    return true;
}

std::string register_digital_asset(OperatorRegistry& registry, DigitalAsset asset) {
    const std::string op_type = "asset." + asset.name;
    auto shared_asset = std::make_shared<DigitalAsset>(std::move(asset));
    const OperatorRegistry* reg_ptr = &registry;

    OperatorDef def;
    def.type = op_type;
    def.category = shared_asset->category;
    def.description = shared_asset->description;
    def.input_count = 0;
    def.output_count = 1;
    for (const auto& ep : shared_asset->exposed_params) {
        def.params.push_back({ep.asset_param, ep.label, ep.description, ep.default_value});
    }
    def.execute = [shared_asset, reg_ptr](const NodeInstance& node,
                                          const std::vector<GeometryContainer>&,
                                          const EvalContext& ctx) -> OpResult {
        OpResult res;
        Graph local = shared_asset->internal_graph;
        local.clear_cache();
        for (const auto& ep : shared_asset->exposed_params) {
            const auto it = node.params.find(ep.asset_param);
            if (it != node.params.end()) {
                local.set_param(ep.target_node, ep.target_param, it->second);
            }
        }
        const auto cook = local.cook_output(*reg_ptr, ctx);
        if (!cook.ok) {
            res.error = cook.error;
            return res;
        }
        res.output = cook.output;
        res.pcie_upload_bytes = cook.total_pcie_upload_bytes;
        res.pcie_download_bytes = cook.total_pcie_download_bytes;
        for (const auto& p : cook.profiles) {
            if (p.used_gpu) res.used_gpu = true;
            res.gpu_ms += p.gpu_ms;
        }
        res.ok = true;
        return res;
    };

    registry.register_op(std::move(def));
    return op_type;
}

} // namespace sx::graph
