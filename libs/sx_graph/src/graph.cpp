#include "sx/graph/graph.hpp"

#include "sx/io/exchange.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <limits>
#include <unordered_set>

namespace sx::graph {

namespace {

nlohmann::json param_to_json(const ParamValue& v) {
    return std::visit([](const auto& val) -> nlohmann::json { return val; }, v);
}

// Saturating double -> int64 conversion (a plain cast is undefined behaviour out of range or for NaN).
int64_t double_to_i64(double d) {
    if (!(d == d)) return 0;
    if (d >= 9.2233720368547748e18) return std::numeric_limits<int64_t>::max();
    if (d <= -9.2233720368547748e18) return std::numeric_limits<int64_t>::min();
    return static_cast<int64_t>(d);
}

ParamValue json_to_param(const nlohmann::json& j, const ParamValue* hint = nullptr) {
    if (hint) {
        // The declared parameter type wins: a flag declared as an integer accepts JSON true/false
        // and a flag declared as a bool accepts 0/1, instead of silently falling back to the default.
        if (std::holds_alternative<bool>(*hint)) {
            if (j.is_boolean()) return j.get<bool>();
            if (j.is_number()) return j.get<double>() != 0.0;
        }
        if (std::holds_alternative<int64_t>(*hint)) {
            if (j.is_boolean()) return int64_t{j.get<bool>() ? 1 : 0};
            if (j.is_number_integer()) return j.get<int64_t>();
            if (j.is_number()) return double_to_i64(j.get<double>());
        }
        if (std::holds_alternative<double>(*hint)) {
            if (j.is_number()) return j.get<double>();
            if (j.is_boolean()) return j.get<bool>() ? 1.0 : 0.0;
        }
        if (std::holds_alternative<std::string>(*hint) && j.is_string()) return j.get<std::string>();
    }
    if (j.is_boolean()) return j.get<bool>();
    if (j.is_number_integer()) return j.get<int64_t>();
    if (j.is_number_float()) return j.get<double>();
    if (j.is_string()) return j.get<std::string>();
    // Structured values (brush strokes, zones, rules...) are stored as their JSON text.
    if (j.is_array() || j.is_object()) return j.dump();
    return hint ? *hint : ParamValue{std::string{}};
}

std::size_t approx_bytes(const PolyMesh& m) {
    return m.vertex_count() * (m.colors ? 44u : 32u) + m.triangle_count() * 12u;
}

// Approximate memory held by a cooked result (shared columns are counted in full).
std::size_t approx_bytes(const GeometryContainer& g) {
    std::size_t bytes = 0;
    if (g.heightfield) {
        for (const auto& [_, layer] : g.heightfield->layers) bytes += layer.element_count * sizeof(float);
    }
    if (g.mesh) bytes += approx_bytes(*g.mesh);
    if (g.points) bytes += g.points->count() * (32u + g.points->float_attrs.size() * sizeof(float));
    if (g.instances) {
        bytes += g.instances->count() * 72u;
        for (const auto& p : g.instances->prototypes) {
            if (p.mesh) bytes += approx_bytes(*p.mesh);
        }
    }
    if (g.curves) {
        for (const auto& e : g.curves->edges) bytes += sizeof(e) + e.samples.size() * sizeof(Vec3f);
    }
    if (g.city) bytes += g.city->buildings.size() * 32768u;
    if (g.navigation) bytes += g.navigation->waypoints.size() * sizeof(NavWaypoint) + g.navigation->links.size() * sizeof(NavLink);
    if (g.micro_details) bytes += g.micro_details->count() * 40u;
    if (g.sdf) bytes += g.sdf->values.size() * sizeof(float);
    if (g.destruction) {
        const auto& d = *g.destruction;
        bytes += d.frame_transforms.size() * sizeof(SimFrameTransform) + d.debris_positions.size() * sizeof(Vec3f);
        for (const auto& p : d.pieces) {
            bytes += sizeof(p) + p.local_positions.size() * 44u + p.local_indices.size() * sizeof(uint32_t) +
                     p.convex_hull_points.size() * sizeof(Vec3f);
        }
        if (d.baked_ruins_mesh) bytes += approx_bytes(*d.baked_ruins_mesh);
    }
    return bytes;
}

constexpr std::size_t kMaxHistoryEntryBytes = 128u * 1024u * 1024u;

} // namespace

int64_t param_i64(const NodeInstance& node, const std::string& name, int64_t fallback) {
    const auto it = node.params.find(name);
    if (it == node.params.end()) return fallback;
    if (const auto* v = std::get_if<int64_t>(&it->second)) return *v;
    if (const auto* d = std::get_if<double>(&it->second)) return double_to_i64(*d);
    if (const auto* b = std::get_if<bool>(&it->second)) return *b ? 1 : 0;
    return fallback;
}

double param_f64(const NodeInstance& node, const std::string& name, double fallback) {
    const auto it = node.params.find(name);
    if (it == node.params.end()) return fallback;
    if (const auto* d = std::get_if<double>(&it->second)) return (*d == *d) ? *d : fallback; // NaN -> default
    if (const auto* v = std::get_if<int64_t>(&it->second)) return static_cast<double>(*v);
    if (const auto* b = std::get_if<bool>(&it->second)) return *b ? 1.0 : 0.0;
    return fallback;
}

bool param_bool(const NodeInstance& node, const std::string& name, bool fallback) {
    const auto it = node.params.find(name);
    if (it == node.params.end()) return fallback;
    if (const auto* b = std::get_if<bool>(&it->second)) return *b;
    if (const auto* v = std::get_if<int64_t>(&it->second)) return *v != 0;
    if (const auto* d = std::get_if<double>(&it->second)) return *d != 0.0;
    return fallback;
}

std::string param_str(const NodeInstance& node, const std::string& name, const std::string& fallback) {
    const auto it = node.params.find(name);
    if (it == node.params.end()) return fallback;
    if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
    return fallback;
}

FloatColumnPtr resolve_heightfield_cpu(const Heightfield& hf,
                                       const std::string& layer_name,
                                       const EvalContext& ctx,
                                       uint64_t* pcie_download_bytes_out,
                                       std::string* error_out) {
    if (auto col = hf.layer(layer_name)) {
        return col;
    }
    if (ctx.gpu && ctx.gpu->is_ready()) {
        return ctx.gpu->ensure_layer_on_cpu(hf, layer_name, pcie_download_bytes_out, error_out);
    }
    if (error_out) *error_out = "Layer not available on CPU and no GPU context to download: " + layer_name;
    return nullptr;
}

void OperatorRegistry::register_op(OperatorDef def) {
    const std::string key = def.type;
    ops_[key] = std::move(def);
}

const OperatorDef* OperatorRegistry::find(const std::string& type) const {
    const auto it = ops_.find(type);
    return it == ops_.end() ? nullptr : &it->second;
}

std::vector<const OperatorDef*> OperatorRegistry::list() const {
    std::vector<const OperatorDef*> result;
    result.reserve(ops_.size());
    for (const auto& [_, def] : ops_) {
        result.push_back(&def);
    }
    return result;
}

NodeId Graph::add_node(const std::string& type,
                       const OperatorRegistry& registry,
                       std::string name,
                       float pos_x,
                       float pos_y) {
    const OperatorDef* def = registry.find(type);
    if (!def) {
        return 0;
    }

    NodeInstance node;
    node.id = next_id_++;
    node.type = type;
    node.name = name.empty() ? (type + "_" + std::to_string(node.id)) : std::move(name);
    node.pos_x = pos_x;
    node.pos_y = pos_y;
    for (const auto& spec : def->params) {
        node.params[spec.name] = spec.default_value;
    }
    node.input_count = def->input_count;
    node.output_count = def->output_count;

    const NodeId id = node.id;
    nodes_[id] = std::move(node);
    output_node_ = id;
    return id;
}

bool Graph::remove_node(NodeId id) {
    if (nodes_.erase(id) == 0) {
        return false;
    }
    links_.erase(std::remove_if(links_.begin(), links_.end(),
                                [id](const Link& l) { return l.from_node == id || l.to_node == id; }),
                 links_.end());
    cache_.erase(id);
    if (output_node_ == id) {
        output_node_ = nodes_.empty() ? 0 : nodes_.rbegin()->first;
    }
    return true;
}

bool Graph::connect(NodeId from_node, uint32_t from_port, NodeId to_node, uint32_t to_port, std::string* error_out) {
    if (from_node == to_node) {
        if (error_out) *error_out = "Self-connection is not allowed";
        return false;
    }
    if (!nodes_.contains(from_node) || !nodes_.contains(to_node)) {
        if (error_out) *error_out = "Source or destination node does not exist";
        return false;
    }

    const NodeInstance& src = nodes_.at(from_node);
    const NodeInstance& dst = nodes_.at(to_node);
    if (from_port >= src.output_count) {
        if (error_out) *error_out = src.type + " has no output port " + std::to_string(from_port);
        return false;
    }
    if (to_port >= dst.input_count) {
        if (error_out) *error_out = dst.type + " has no input port " + std::to_string(to_port);
        return false;
    }

    // A rejected connection must leave the graph as it was, the link it would have replaced included.
    const std::vector<Link> previous = links_;
    disconnect(to_node, to_port);
    links_.push_back({from_node, from_port, to_node, to_port});

    std::vector<NodeId> order;
    if (!topological_order(to_node, order, error_out)) {
        links_ = previous;
        return false;
    }
    return true;
}

bool Graph::disconnect(NodeId to_node, uint32_t to_port) {
    const auto before = links_.size();
    links_.erase(std::remove_if(links_.begin(), links_.end(),
                                [to_node, to_port](const Link& l) {
                                    return l.to_node == to_node && l.to_port == to_port;
                                }),
                 links_.end());
    return links_.size() != before;
}

bool Graph::set_param(NodeId id, const std::string& param_name, ParamValue value) {
    auto* node = find_node(id);
    if (!node) {
        return false;
    }
    const auto it = node->params.find(param_name);
    if (it == node->params.end()) {
        return false;
    }
    it->second = std::move(value);
    return true;
}

NodeInstance* Graph::find_node(NodeId id) {
    const auto it = nodes_.find(id);
    return it == nodes_.end() ? nullptr : &it->second;
}

const NodeInstance* Graph::find_node(NodeId id) const {
    const auto it = nodes_.find(id);
    return it == nodes_.end() ? nullptr : &it->second;
}

bool Graph::set_output_node(NodeId id) {
    if (id != 0 && !nodes_.contains(id)) return false;
    output_node_ = id;
    return true;
}

void Graph::clear_cache() {
    cache_.clear();
}

void Graph::adopt_cache(Graph& previous) {
    if (&previous == this) return;
    for (auto& [id, slot] : previous.cache_) {
        if (nodes_.contains(id) && !cache_.contains(id)) cache_[id] = std::move(slot);
    }
    previous.cache_.clear();
}

bool Graph::topological_order(NodeId target, std::vector<NodeId>& out_order, std::string* error_out) const {
    enum class Mark : uint8_t { Unvisited, Visiting, Visited };
    std::unordered_map<NodeId, Mark> marks;
    out_order.clear();

    std::function<bool(NodeId)> dfs = [&](NodeId current) -> bool {
        const auto m = marks[current];
        if (m == Mark::Visiting) {
            if (error_out) *error_out = "Cycle detected in graph";
            return false;
        }
        if (m == Mark::Visited) {
            return true;
        }
        if (!nodes_.contains(current)) {
            if (error_out) *error_out = "Missing node id: " + std::to_string(current);
            return false;
        }
        marks[current] = Mark::Visiting;
        for (const auto& l : links_) {
            if (l.to_node == current) {
                if (!dfs(l.from_node)) {
                    return false;
                }
            }
        }
        marks[current] = Mark::Visited;
        out_order.push_back(current);
        return true;
    };

    return dfs(target);
}

Hash128 Graph::compute_node_hash(const NodeInstance& node,
                                 const OperatorDef& def,
                                 const std::vector<Hash128>& input_hashes) const {
    Hasher h;
    h.update(node.type);
    h.update_u64(static_cast<uint64_t>(input_hashes.size()));
    for (const auto& ih : input_hashes) {
        h.update_u64(ih.lo);
        h.update_u64(ih.hi);
    }
    for (const auto& [k, v] : node.params) {
        h.update(k);
        std::visit(
            [&](const auto& val) {
                using T = std::decay_t<decltype(val)>;
                if constexpr (std::is_same_v<T, int64_t>) {
                    h.update("i");
                    h.update_u64(static_cast<uint64_t>(val));
                } else if constexpr (std::is_same_v<T, double>) {
                    h.update("f");
                    h.update_f64(val);
                } else if constexpr (std::is_same_v<T, bool>) {
                    h.update("b");
                    h.update_u64(val ? 1ull : 0ull);
                } else if constexpr (std::is_same_v<T, std::string>) {
                    h.update("s");
                    h.update(val);
                }
            },
            v);
    }
    if (def.dynamic_hash) {
        h.update("dyn");
        h.update(def.dynamic_hash(node));
    }
    return h.finalize();
}

CookReport Graph::cook(NodeId target_node, const OperatorRegistry& registry, const EvalContext& ctx) {
    CookReport report;
    report.target_node = target_node;
    const auto cook_start = std::chrono::steady_clock::now();

    std::vector<NodeId> order;
    if (!topological_order(target_node, order, &report.error)) {
        return report;
    }

    std::unordered_map<NodeId, Hash128> node_hashes;
    std::unordered_map<NodeId, GeometryContainer> outputs;
    // Nodes whose result must not be reused. Their content hash does not tell two executions apart, so the
    // nodes that read them, directly or not, always run again too.
    std::unordered_set<NodeId> transient;

    for (NodeId id : order) {
        const NodeInstance& node = nodes_.at(id);
        const OperatorDef* def = registry.find(node.type);
        if (!def) {
            report.error = "Unknown operator type: " + node.type;
            return report;
        }

        std::vector<GeometryContainer> inputs(def->input_count);
        std::vector<Hash128> input_hashes(def->input_count);
        bool reusable = true;
        for (const auto& l : links_) {
            if (l.to_node == id && l.to_port < def->input_count) {
                inputs[l.to_port] = outputs[l.from_node];
                input_hashes[l.to_port] = node_hashes[l.from_node];
                if (transient.contains(l.from_node)) reusable = false;
            }
        }

        Hash128 content_hash;
        try {
            content_hash = compute_node_hash(node, *def, input_hashes);
        } catch (const std::exception& e) {
            // The external state of a node (file dates...) depends on its untrusted parameters.
            report.error = "Node " + std::to_string(id) + " (" + node.type + ") failed: " + e.what();
            return report;
        }
        node_hashes[id] = content_hash;

        NodeExecProfile prof;
        prof.node_id = id;
        prof.node_type = node.type;
        prof.content_hash = content_hash;

        CacheSlot& slot = cache_[id];
        const auto hit = std::find_if(slot.begin(), slot.end(), [&](const CacheEntry& e) {
            return reusable && e.hash == content_hash &&
                   std::all_of(e.file_tokens.begin(), e.file_tokens.end(), [](const auto& ft) {
                       return io::file_mtime_token(ft.first) == ft.second;
                   });
        });
        if (hit != slot.end()) {
            std::rotate(slot.begin(), hit, hit + 1); // Most recent first
            outputs[id] = slot.front().output;
            prof.cache_hit = true;
            prof.used_gpu = slot.front().used_gpu;
            for (const auto& ft : slot.front().file_tokens) report.written_files.push_back(ft.first);
            report.profiles.push_back(prof);
            continue;
        }

        const auto t0 = std::chrono::steady_clock::now();
        OpResult res;
        try {
            res = def->execute(node, inputs, ctx);
        } catch (const std::exception& e) {
            // Operators parse untrusted JSON parameters; a malformed value must fail the node, not the host.
            res = OpResult{};
            res.error = std::string("unhandled exception: ") + e.what();
        } catch (...) {
            res = OpResult{};
            res.error = "unhandled non-standard exception";
        }
        const auto t1 = std::chrono::steady_clock::now();
        prof.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        prof.used_gpu = res.used_gpu;
        prof.gpu_ms = res.gpu_ms;
        prof.pcie_upload_bytes = res.pcie_upload_bytes;
        prof.pcie_download_bytes = res.pcie_download_bytes;

        report.total_pcie_upload_bytes += res.pcie_upload_bytes;
        report.total_pcie_download_bytes += res.pcie_download_bytes;

        if (!res.ok) {
            report.error = "Node " + std::to_string(id) + " (" + node.type + ") failed: " + res.error;
            report.profiles.push_back(prof);
            report.total_ms = std::chrono::duration<double, std::milli>(t1 - cook_start).count();
            return report;
        }

        std::erase_if(slot, [&](const CacheEntry& e) { return e.hash == content_hash; });
        if (!slot.empty() && approx_bytes(slot.front().output) > kMaxHistoryEntryBytes) slot.clear();
        report.written_files.insert(report.written_files.end(), res.written_files.begin(), res.written_files.end());
        if (!res.cacheable || !reusable) {
            transient.insert(id);
            report.cacheable = false;
        } else {
            CacheEntry entry{content_hash, res.output, res.used_gpu, {}};
            for (const auto& file : res.written_files) entry.file_tokens.emplace_back(file, io::file_mtime_token(file));
            slot.insert(slot.begin(), std::move(entry));
        }
        if (slot.size() > 2) slot.resize(2);
        outputs[id] = std::move(res.output);
        report.profiles.push_back(prof);
    }

    report.output = outputs[target_node];
    report.ok = true;
    const auto cook_end = std::chrono::steady_clock::now();
    report.total_ms = std::chrono::duration<double, std::milli>(cook_end - cook_start).count();
    return report;
}

CookReport Graph::cook_output(const OperatorRegistry& registry, const EvalContext& ctx) {
    if (output_node_ == 0) {
        CookReport report;
        report.error = "Graph has no output node";
        return report;
    }
    return cook(output_node_, registry, ctx);
}

nlohmann::json Graph::to_json() const {
    nlohmann::json j;
    j["version"] = 1;
    j["output_node"] = output_node_;

    nlohmann::json jnodes = nlohmann::json::array();
    for (const auto& [_, n] : nodes_) {
        nlohmann::json jn;
        jn["id"] = n.id;
        jn["type"] = n.type;
        jn["name"] = n.name;
        jn["pos"] = {n.pos_x, n.pos_y};
        nlohmann::json jparams = nlohmann::json::object();
        for (const auto& [k, v] : n.params) {
            jparams[k] = param_to_json(v);
        }
        jn["params"] = std::move(jparams);
        jnodes.push_back(std::move(jn));
    }
    j["nodes"] = std::move(jnodes);

    nlohmann::json jlinks = nlohmann::json::array();
    for (const auto& l : links_) {
        jlinks.push_back({
            {"from_node", l.from_node},
            {"from_port", l.from_port},
            {"to_node", l.to_node},
            {"to_port", l.to_port},
        });
    }
    j["links"] = std::move(jlinks);
    return j;
}

bool Graph::from_json(const nlohmann::json& j,
                      const OperatorRegistry& registry,
                      Graph& out_graph,
                      std::string* error_out) try {
    Graph g;
    if (!j.is_object() || !j.contains("nodes") || !j["nodes"].is_array()) {
        if (error_out) *error_out = "Graph JSON must contain a 'nodes' array";
        return false;
    }

    NodeId max_id = 0;
    for (const auto& jn : j["nodes"]) {
        if (!jn.contains("id") || !jn.contains("type")) {
            if (error_out) *error_out = "Each node requires 'id' and 'type'";
            return false;
        }
        const NodeId id = jn["id"].get<NodeId>();
        if (id == 0 || id == std::numeric_limits<NodeId>::max() || g.nodes_.contains(id)) {
            if (error_out) *error_out = "Invalid or duplicate node id: " + std::to_string(id);
            return false;
        }
        const std::string type = jn["type"].get<std::string>();
        const OperatorDef* def = registry.find(type);
        if (!def) {
            if (error_out) *error_out = "Unknown operator type in JSON: " + type;
            return false;
        }

        NodeInstance node;
        node.id = id;
        node.type = type;
        node.name = jn.value("name", type + "_" + std::to_string(id));
        node.input_count = def->input_count;
        node.output_count = def->output_count;
        if (jn.contains("pos") && jn["pos"].is_array() && jn["pos"].size() == 2) {
            node.pos_x = jn["pos"][0].get<float>();
            node.pos_y = jn["pos"][1].get<float>();
        }
        for (const auto& spec : def->params) {
            node.params[spec.name] = spec.default_value;
        }
        if (jn.contains("params") && jn["params"].is_object()) {
            for (const auto& [k, v] : jn["params"].items()) {
                const ParamValue* hint = nullptr;
                const auto it = node.params.find(k);
                if (it != node.params.end()) {
                    hint = &it->second;
                }
                node.params[k] = json_to_param(v, hint);
            }
        }
        g.nodes_[id] = std::move(node);
        if (id > max_id) max_id = id;
    }
    g.next_id_ = max_id + 1;

    if (j.contains("links") && j["links"].is_array()) {
        for (const auto& jl : j["links"]) {
            // Older versions accepted links to ports that do not exist and ignored them when cooking.
            const auto* dst = g.find_node(jl.at("to_node").get<NodeId>());
            const auto* src = g.find_node(jl.at("from_node").get<NodeId>());
            if (dst && src && (jl.value("to_port", 0u) >= dst->input_count ||
                               jl.value("from_port", 0u) >= src->output_count)) {
                continue;
            }
            if (!g.connect(jl.at("from_node").get<NodeId>(),
                           jl.value("from_port", 0u),
                           jl.at("to_node").get<NodeId>(),
                           jl.value("to_port", 0u),
                           error_out)) {
                return false;
            }
        }
    }

    const NodeId wanted = j.contains("output_node") ? j["output_node"].get<NodeId>() : 0;
    if (!g.set_output_node(wanted)) {
        if (error_out) *error_out = "output_node " + std::to_string(wanted) + " does not exist";
        return false;
    }
    if (wanted == 0 && !g.nodes_.empty()) {
        g.output_node_ = g.nodes_.rbegin()->first;
    }

    out_graph = std::move(g);
    return true;
} catch (const nlohmann::json::exception& e) {
    if (error_out) *error_out = std::string("Malformed graph JSON: ") + e.what();
    return false;
}

void GraphHistory::reset(const Graph& initial_state) {
    states_.clear();
    states_.push_back(initial_state.to_json());
    cursor_ = 0;
}

void GraphHistory::push(const Graph& state) {
    const nlohmann::json snap = state.to_json();
    if (!states_.empty() && states_[cursor_] == snap) {
        return; // No-op duplicate snapshot
    }
    if (!states_.empty() && cursor_ + 1 < states_.size()) {
        states_.erase(states_.begin() + static_cast<std::ptrdiff_t>(cursor_ + 1), states_.end());
    }
    states_.push_back(snap);
    if (states_.size() > max_entries_) {
        states_.erase(states_.begin());
    }
    cursor_ = states_.size() - 1;
}

bool GraphHistory::undo(Graph& target, const OperatorRegistry& registry, std::string* error_out) {
    if (!can_undo()) return false;
    Graph restored;
    if (!Graph::from_json(states_[cursor_ - 1], registry, restored, error_out)) return false;
    --cursor_;
    restored.adopt_cache(target);
    target = std::move(restored);
    return true;
}

bool GraphHistory::redo(Graph& target, const OperatorRegistry& registry, std::string* error_out) {
    if (!can_redo()) return false;
    Graph restored;
    if (!Graph::from_json(states_[cursor_ + 1], registry, restored, error_out)) return false;
    ++cursor_;
    restored.adopt_cache(target);
    target = std::move(restored);
    return true;
}

} // namespace sx::graph
