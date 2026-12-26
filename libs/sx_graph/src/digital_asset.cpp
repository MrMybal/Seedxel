#include "sx/graph/digital_asset.hpp"

#include "sx/core/file.hpp"

#include <algorithm>
#include <memory>
#include <string_view>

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

// Types of the assets being evaluated on this thread. An asset may contain other assets, but one that contains
// itself (an older version registered under the same name, for instance) would never end.
thread_local std::vector<std::string_view> t_active_assets;

class ActiveAsset {
public:
    explicit ActiveAsset(std::string_view type)
        : entered_(std::find(t_active_assets.begin(), t_active_assets.end(), type) == t_active_assets.end()) {
        if (entered_) t_active_assets.push_back(type);
    }
    ~ActiveAsset() {
        if (entered_) t_active_assets.pop_back();
    }
    ActiveAsset(const ActiveAsset&) = delete;
    ActiveAsset& operator=(const ActiveAsset&) = delete;
    bool entered() const { return entered_; }

private:
    bool entered_;
};

// The graph of an asset with the parameters of one instance applied.
bool instantiate(const DigitalAsset& asset, const NodeInstance& node, Graph& out, std::string& error) {
    out = asset.internal_graph;
    out.clear_cache();
    for (const auto& ep : asset.exposed_params) {
        const auto it = node.params.find(ep.asset_param);
        if (it != node.params.end() && !out.set_param(ep.target_node, ep.target_param, it->second)) {
            error = node.type + ": parameter '" + ep.asset_param + "' targets '" + ep.target_param + "' of node " +
                    std::to_string(ep.target_node) + ", which its graph does not have";
            return false;
        }
    }
    return true;
}

} // namespace

bool save_digital_asset(const std::string& path,
                        const DigitalAsset& asset,
                        std::string* error_out) {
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

    std::string error;
    if (!write_file(path, j.dump(2) + '\n', &error)) {
        if (error_out) *error_out = "Cannot write .sxa digital asset: " + error;
        return false;
    }
    return true;
}

bool load_digital_asset(const std::string& path,
                        const OperatorRegistry& registry,
                        DigitalAsset& out_asset,
                        std::string* error_out) try {
    std::string text, error;
    if (!read_file(path, text, &error)) {
        if (error_out) *error_out = "Cannot open .sxa digital asset: " + error;
        return false;
    }
    const nlohmann::json j = nlohmann::json::parse(text);

    DigitalAsset a;
    a.name = j.at("name").get<std::string>();
    a.version = j.value("version", std::string("1.0.0"));
    a.category = j.value("category", std::string("DigitalAsset"));
    a.description = j.value("description", std::string{});

    if (!Graph::from_json(j.at("graph"), registry, a.internal_graph, error_out)) {
        return false;
    }

    if (j.contains("exposed_params") && j.at("exposed_params").is_array()) {
        for (const auto& jp : j.at("exposed_params")) {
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
} catch (const nlohmann::json::exception& e) {
    if (error_out) *error_out = "Invalid .sxa digital asset " + path + ": " + e.what();
    return false;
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
        const ActiveAsset active(node.type);
        if (!active.entered()) {
            res.error = node.type + " contains itself";
            return res;
        }
        Graph local;
        if (!instantiate(*shared_asset, node, local, res.error)) return res;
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
        res.written_files = cook.written_files;
        res.cacheable = cook.cacheable;
        res.ok = true;
        return res;
    };
    // The files read inside the asset are part of its state, like those of a node placed directly in the graph.
    def.dynamic_hash = [shared_asset, reg_ptr](const NodeInstance& node) -> std::string {
        const ActiveAsset active(node.type);
        Graph local;
        std::string token, error;
        if (!active.entered() || !instantiate(*shared_asset, node, local, error)) return token;
        for (const auto& [id, inner] : local.nodes()) {
            const OperatorDef* inner_def = reg_ptr->find(inner.type);
            if (inner_def && inner_def->dynamic_hash) token += std::to_string(id) + '=' + inner_def->dynamic_hash(inner) + ';';
        }
        return token;
    };

    registry.register_op(std::move(def));
    return op_type;
}

} // namespace sx::graph
