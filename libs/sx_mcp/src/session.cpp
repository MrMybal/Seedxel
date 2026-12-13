#include "sx/mcp/session.hpp"
#include "sx/core/image_io.hpp"
#include "sx/graph/digital_asset.hpp"
#include "sx/graph/tiled_world.hpp"
#include "sx/io/exchange.hpp"
#include "sx/ops/ai_ops.hpp"
#include "sx/ops/city_ops.hpp"
#include "sx/ops/game_ops.hpp"
#include "sx/ops/geo_ops.hpp"
#include "sx/ops/physics_ops.hpp"
#include "sx/ops/sdf_ops.hpp"
#include "sx/ops/sim_ops.hpp"
#include "sx/ops/world_ops.hpp"
#include "sx/viewport/renderer_3d.hpp"

namespace sx::mcp {

namespace {

graph::ParamValue json_to_param_value(const nlohmann::json& j) {
    if (j.is_boolean()) return j.get<bool>();
    if (j.is_number_integer()) return j.get<int64_t>();
    if (j.is_number_float()) return j.get<double>();
    if (j.is_string()) return j.get<std::string>();
    return j.dump();
}

} // namespace

nlohmann::json cook_report_to_json(const graph::CookReport& report) {
    nlohmann::json j;
    j["ok"] = report.ok;
    j["target_node"] = report.target_node;
    j["total_ms"] = report.total_ms;
    j["pcie_upload_bytes"] = report.total_pcie_upload_bytes;
    j["pcie_download_bytes"] = report.total_pcie_download_bytes;
    if (!report.error.empty()) {
        j["error"] = report.error;
    }

    nlohmann::json profs = nlohmann::json::array();
    for (const auto& p : report.profiles) {
        profs.push_back({
            {"node_id", p.node_id},
            {"node_type", p.node_type},
            {"cache_hit", p.cache_hit},
            {"used_gpu", p.used_gpu},
            {"total_ms", p.total_ms},
            {"gpu_ms", p.gpu_ms},
            {"pcie_upload_bytes", p.pcie_upload_bytes},
            {"pcie_download_bytes", p.pcie_download_bytes},
            {"hash", p.content_hash.to_hex()},
        });
    }
    j["profiles"] = std::move(profs);

    if (report.output.heightfield && !report.output.heightfield->empty()) {
        const auto& hf = *report.output.heightfield;
        nlohmann::json jhf{
            {"width", hf.width},
            {"height", hf.height},
            {"world_size_x", hf.world_size_x},
            {"world_size_z", hf.world_size_z},
            {"layers", hf.layer_names()},
        };
        if (hf.layer("height")) {
            const auto st = hf.compute_stats("height");
            jhf["min"] = st.min_value;
            jhf["max"] = st.max_value;
            jhf["mean"] = st.mean_value;
        }
        j["heightfield"] = std::move(jhf);
    }
    if (report.output.points) {
        const auto b = report.output.points->compute_bounds();
        j["points"] = {
            {"count", report.output.points->count()},
            {"bounds_valid", b.valid},
            {"min", {b.min_pt.x, b.min_pt.y, b.min_pt.z}},
            {"max", {b.max_pt.x, b.max_pt.y, b.max_pt.z}},
        };
    }
    if (report.output.mesh && report.output.mesh->vertex_count() > 0) {
        const auto b = report.output.mesh->compute_bounds();
        j["mesh"] = {
            {"vertices", report.output.mesh->vertex_count()},
            {"triangles", report.output.mesh->triangle_count()},
            {"bounds_valid", b.valid},
        };
    }
    if (report.output.modular_kit) {
        j["modular_kit"] = {
            {"name", report.output.modular_kit->name},
            {"piece_count", report.output.modular_kit->pieces.size()},
        };
    }
    if (report.output.curves && !report.output.curves->empty()) {
        std::size_t bridges = 0;
        for (const auto& e : report.output.curves->edges) {
            if (e.is_bridge) ++bridges;
        }
        j["curves"] = {
            {"nodes", report.output.curves->nodes.size()},
            {"edges", report.output.curves->edges.size()},
            {"intersections", report.output.curves->intersection_count()},
            {"bridges", bridges},
            {"total_length_m", report.output.curves->total_length()},
        };
    }
    if (report.output.instances && !report.output.instances->empty()) {
        j["instances"] = {
            {"count", report.output.instances->count()},
            {"prototypes", report.output.instances->prototypes.size()},
            {"canopy_trees", report.output.instances->count_by_stratum(0)},
            {"shrubs", report.output.instances->count_by_stratum(1)},
            {"ground_and_rocks", report.output.instances->count_by_stratum(2)},
        };
    }
    if (report.output.city && !report.output.city->empty()) {
        j["city"] = {
            {"buildings", report.output.city->buildings.size()},
            {"rooms", report.output.city->total_rooms()},
            {"furniture", report.output.city->total_furniture()},
            {"modular_placements", report.output.city->total_modular_placements()},
            {"street_props", report.output.city->street_props.size()},
            {"window_partition_conflicts", report.output.city->window_partition_conflicts},
        };
    }
    if (report.output.navigation && !report.output.navigation->empty()) {
        j["navigation"] = {
            {"waypoints", report.output.navigation->waypoints.size()},
            {"links", report.output.navigation->links.size()},
            {"smart_objects", report.output.navigation->smart_objects.size()},
            {"reachable_entrances", report.output.navigation->reachable_entrances},
            {"total_entrances", report.output.navigation->total_entrances},
            {"reachable_rooms", report.output.navigation->reachable_rooms},
            {"total_rooms", report.output.navigation->total_rooms},
            {"used_cyvekyr", report.output.navigation->used_cyvekyr},
        };
    }
    if (report.output.micro_details && !report.output.micro_details->empty()) {
        j["micro_details"] = {
            {"total", report.output.micro_details->count()},
            {"fallen_leaves", report.output.micro_details->count_by_kind(MicroDetailKind::FallenLeaf)},
            {"puddles", report.output.micro_details->count_by_kind(MicroDetailKind::Puddle)},
            {"curb_weeds", report.output.micro_details->count_by_kind(MicroDetailKind::CurbWeed)},
            {"pebbles", report.output.micro_details->count_by_kind(MicroDetailKind::Pebble)},
            {"urban_trash", report.output.micro_details->count_by_kind(MicroDetailKind::UrbanTrash)},
        };
    }
    if (report.output.destruction && !report.output.destruction->empty()) {
        j["destruction"] = {
            {"pieces", report.output.destruction->pieces.size()},
            {"constraints", report.output.destruction->constraints.size()},
            {"broken_constraints", report.output.destruction->broken_constraint_count()},
            {"sim_frames", report.output.destruction->sim_frames},
            {"debris", report.output.destruction->debris_positions.size()},
            {"used_cyphys", report.output.destruction->used_cyphys},
        };
    }
    if (report.output.game_package && !report.output.game_package->empty()) {
        j["game_package"] = {
            {"cells", report.output.game_package->cells.size()},
            {"simplified_colliders", report.output.game_package->simplified_colliders.size()},
            {"total_buildings", report.output.game_package->total_buildings},
            {"interior_cells", report.output.game_package->total_interior_cells},
            {"total_instances", report.output.game_package->total_instances},
            {"max_cell_vram_mb", report.output.game_package->max_cell_vram_mb},
            {"over_budget_cells", report.output.game_package->over_budget_cells},
            {"micro_strategy", report.output.game_package->micro_strategy},
            {"manifest_path", report.output.game_package->manifest_path},
        };
    }
    if (report.output.dataset_report && !report.output.dataset_report->empty()) {
        j["dataset"] = {
            {"output_dir", report.output.dataset_report->output_dir},
            {"manifest_path", report.output.dataset_report->manifest_path},
            {"patches_bin_path", report.output.dataset_report->patches_bin_path},
            {"resolution", report.output.dataset_report->resolution},
            {"total_samples", report.output.dataset_report->total_samples},
            {"train_count", report.output.dataset_report->train_count},
            {"val_count", report.output.dataset_report->val_count},
            {"test_count", report.output.dataset_report->test_count},
            {"total_training_patches", report.output.dataset_report->total_training_patches},
            {"total_ms", report.output.dataset_report->total_ms},
        };
    }
    if (report.output.neural_report && !report.output.neural_report->empty()) {
        j["neural_infer"] = {
            {"model_name", report.output.neural_report->model_name},
            {"model_path", report.output.neural_report->model_path},
            {"task", report.output.neural_report->task},
            {"output_layer", report.output.neural_report->output_layer},
            {"train_ms", report.output.neural_report->train_ms},
            {"infer_ms", report.output.neural_report->infer_ms},
            {"used_cynnl", report.output.neural_report->used_cynnl},
            {"elements_processed", report.output.neural_report->elements_processed},
            {"train_epochs", report.output.neural_report->train_loss_history.size()},
        };
    }
    if (!report.output.metadata.empty()) {
        j["metadata"] = report.output.metadata;
    }
    return j;
}

Session::Session() : registry_(graph::OperatorRegistry::create_default()) {
    ops::register_world_operators(registry_);
    ops::register_city_operators(registry_);
    ops::register_physics_operators(registry_);
    ops::register_game_operators(registry_);
    ops::register_ai_operators(registry_);
    ops::register_sdf_operators(registry_);
    ops::register_geo_operators(registry_);
    ops::register_sim_operators(registry_);
}

bool Session::init_gpu(const std::vector<const char*>& extra_instance_extensions,
                       bool enable_swapchain,
                       std::string* error_out) {
    return gpu_.init(extra_instance_extensions, enable_swapchain, error_out);
}

void Session::create_demo_graph() {
    graph_ = graph::Graph{};
    const auto n_terrain = graph_.add_node("terrain.generate_gpu", registry_, "AlpineTerrain", 60.0f, 120.0f);
    const auto n_erode = graph_.add_node("terrain.erode_gpu", registry_, "HydraulicThermalErode", 310.0f, 120.0f);
    const auto n_masks = graph_.add_node("terrain.masks_gpu", registry_, "SlopeCurvatureMasks", 560.0f, 120.0f);
    const auto n_scatter = graph_.add_node("scatter.points", registry_, "ForestScatter", 810.0f, 120.0f);
    graph_.set_param(n_scatter, "count", int64_t{3500});
    graph_.connect(n_terrain, 0, n_erode, 0);
    graph_.connect(n_erode, 0, n_masks, 0);
    graph_.connect(n_masks, 0, n_scatter, 0);
    graph_.set_output_node(n_scatter);
}

void Session::create_world_demo_graph() {
    graph_ = graph::Graph{};
    const auto n_terrain = graph_.add_node("terrain.generate_gpu", registry_, "MacroTerrain", 40.0f, 120.0f);
    const auto n_erode = graph_.add_node("terrain.erode_gpu", registry_, "ErosionGPU", 260.0f, 120.0f);
    const auto n_masks = graph_.add_node("terrain.masks_gpu", registry_, "MasksGPU", 480.0f, 120.0f);
    const auto n_roads = graph_.add_node("roads.generate_network", registry_, "RoadNetwork", 700.0f, 120.0f);
    const auto n_grade = graph_.add_node("roads.grade_terrain", registry_, "GradeTerrain", 920.0f, 120.0f);
    const auto n_foliage = graph_.add_node("foliage.ecosystem", registry_, "EcosystemFoliage", 1140.0f, 120.0f);

    graph_.connect(n_terrain, 0, n_erode, 0);
    graph_.connect(n_erode, 0, n_masks, 0);
    graph_.connect(n_masks, 0, n_roads, 0);
    graph_.connect(n_roads, 0, n_grade, 0);
    graph_.connect(n_grade, 0, n_foliage, 0);
    graph_.set_output_node(n_foliage);
}

void Session::create_city_demo_graph() {
    graph_ = graph::Graph{};
    const auto n_terrain = graph_.add_node("terrain.generate_gpu", registry_, "MacroTerrain", 30.0f, 120.0f);
    const auto n_erode = graph_.add_node("terrain.erode_gpu", registry_, "ErosionGPU", 240.0f, 120.0f);
    const auto n_masks = graph_.add_node("terrain.masks_gpu", registry_, "MasksGPU", 450.0f, 120.0f);
    const auto n_roads = graph_.add_node("roads.generate_network", registry_, "RoadNetwork", 660.0f, 120.0f);
    const auto n_grade = graph_.add_node("roads.grade_terrain", registry_, "GradeTerrain", 870.0f, 120.0f);
    const auto n_city = graph_.add_node("city.generate_buildings", registry_, "CityBuildingsAtoZ", 1080.0f, 120.0f);
    const auto n_nav = graph_.add_node("nav.build_city_graph", registry_, "CityNavigationNPC", 1290.0f, 120.0f);
    const auto n_foliage = graph_.add_node("foliage.ecosystem", registry_, "UrbanNatureFoliage", 1500.0f, 120.0f);
    const auto n_micro = graph_.add_node("details.micro_scatter_cm", registry_, "MicroDetailsCM", 1710.0f, 120.0f);

    graph_.set_param(n_terrain, "amplitude", 90.0); // Gentler basin for richer city layout
    graph_.set_param(n_city, "max_buildings", int64_t{220}); // Populate downtown, avenues & residential districts
    graph_.connect(n_terrain, 0, n_erode, 0);
    graph_.connect(n_erode, 0, n_masks, 0);
    graph_.connect(n_masks, 0, n_roads, 0);
    graph_.connect(n_roads, 0, n_grade, 0);
    graph_.connect(n_grade, 0, n_city, 0);
    graph_.connect(n_city, 0, n_nav, 0);
    graph_.connect(n_nav, 0, n_foliage, 0);
    graph_.connect(n_foliage, 0, n_micro, 0);
    graph_.set_output_node(n_micro);
}

void Session::create_sdf_demo_graph() {
    graph_ = graph::Graph{};
    const auto n_arch = graph_.add_node("sdf.create_cliff_arch", registry_, "CliffArchSDF", 80.0f, 120.0f);
    const auto n_cave = graph_.add_node("sdf.carve_cave", registry_, "CarveCave", 340.0f, 120.0f);
    const auto n_mesh = graph_.add_node("sdf.to_mesh", registry_, "ExtractSdfMesh", 600.0f, 120.0f);
    graph_.connect(n_arch, 0, n_cave, 0);
    graph_.connect(n_cave, 0, n_mesh, 0);
    graph_.set_output_node(n_mesh);
}

void Session::create_unified_world_demo_graph() {
    graph_ = graph::Graph{};
    const auto n_terrain = graph_.add_node("terrain.generate_gpu", registry_, "AlpineBasin", 30.0f, 120.0f);
    const auto n_erode   = graph_.add_node("terrain.erode_gpu", registry_, "ErosionGPU", 230.0f, 120.0f);
    const auto n_masks   = graph_.add_node("terrain.masks_gpu", registry_, "MasksGPU", 430.0f, 120.0f);
    const auto n_water   = graph_.add_node("water.hydrology_rivers_lakes", registry_, "RiversAndLakes", 630.0f, 120.0f);
    const auto n_biome   = graph_.add_node("biome.climate_seasons", registry_, "AlpineAutumn", 830.0f, 120.0f);
    const auto n_roads   = graph_.add_node("roads.generate_network", registry_, "RoadNetwork", 1030.0f, 120.0f);
    const auto n_grade   = graph_.add_node("roads.grade_terrain", registry_, "GradeTerrain", 1230.0f, 120.0f);
    const auto n_city    = graph_.add_node("city.generate_buildings", registry_, "CityBuildings", 1430.0f, 120.0f);
    const auto n_nav     = graph_.add_node("nav.build_city_graph", registry_, "CyVekyrNav", 1630.0f, 120.0f);
    const auto n_fol     = graph_.add_node("foliage.ecosystem", registry_, "ForestFoliage", 1830.0f, 120.0f);
    const auto n_micro   = graph_.add_node("details.micro_scatter_cm", registry_, "MicroDetailsCM", 2030.0f, 120.0f);
    const auto n_cga     = graph_.add_node("geo.for_each_building", registry_, "CGAPitchedRoofs", 2230.0f, 120.0f);

    graph_.set_param(n_terrain, "amplitude", 115.0);
    graph_.set_param(n_water, "river_count", int64_t{2});
    graph_.set_param(n_water, "lake_level_ratio", 0.16);
    graph_.set_param(n_biome, "season", int64_t{2}); // Crisp Alpine Autumn with snowy peaks
    graph_.set_param(n_city, "max_buildings", int64_t{220});

    graph_.connect(n_terrain, 0, n_erode, 0);
    graph_.connect(n_erode, 0, n_masks, 0);
    graph_.connect(n_masks, 0, n_water, 0);
    graph_.connect(n_water, 0, n_biome, 0);
    graph_.connect(n_biome, 0, n_roads, 0);
    graph_.connect(n_roads, 0, n_grade, 0);
    graph_.connect(n_grade, 0, n_city, 0);
    graph_.connect(n_city, 0, n_nav, 0);
    graph_.connect(n_nav, 0, n_fol, 0);
    graph_.connect(n_fol, 0, n_micro, 0);
    graph_.connect(n_micro, 0, n_cga, 0);
    graph_.set_output_node(n_cga);
}

std::string Session::execute_copilot_command(const std::string& command, bool* out_graph_changed) {
    if (out_graph_changed) *out_graph_changed = false;
    std::string low = command;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    auto append_op = [&](const std::string& op_type, const std::string& label,
                         const std::vector<std::pair<std::string, graph::ParamValue>>& params = {}) -> std::string {
        const auto prev = graph_.output_node();
        const float px = prev ? (graph_.find_node(prev)->pos_x + 220.0f) : 100.0f;
        const float py = prev ? graph_.find_node(prev)->pos_y : 120.0f;
        const auto nid = graph_.add_node(op_type, registry_, label, px, py);
        if (nid == 0) return "Unknown operator: " + op_type;
        if (prev != 0) graph_.connect(prev, 0, nid, 0);
        for (const auto& [k, v] : params) graph_.set_param(nid, k, v);
        graph_.set_output_node(nid);
        if (out_graph_changed) *out_graph_changed = true;
        return "Added node #" + std::to_string(nid) + " [" + op_type + "] -> set as output.";
    };

    if (low.find("help") != std::string::npos || low == "?") {
        return "Seedxel AI Copilot commands (EN/FR):\n"
               "  unified / monde complet  -> Load full unified showcase world\n"
               "  add river / riviere      -> Append water.hydrology_rivers_lakes + CyNFS fluid\n"
               "  winter / hiver / neige   -> Switch biome to Winter snow\n"
               "  autumn / automne         -> Switch biome to Autumn\n"
               "  ruins / ruines / destroy -> Fracture & destroy building (Cyphys)\n"
               "  cables / catenary        -> Generate hanging streetlamp power wires\n"
               "  ivy / lierre             -> Grow climbing ivy vines on facades\n"
               "  cloth / banners / drapeaux -> Simulate wind banners (CyNCH)\n"
               "  crowd / pnj / rig        -> Pose rigged NPCs on Smart Objects (CyKine)\n"
               "  meshlets                 -> Clusterize mesh with Cyprisme\n"
               "  train cynnl              -> Train in-process C++20 CyNNL surrogate\n"
               "  ops                      -> List all registered procedural operators";
    }
    if (low == "ops" || low == "list") {
        std::string s = "Registered Seedxel operators (" + std::to_string(registry_.list().size()) + "):\n";
        for (const auto* d : registry_.list()) s += "  - " + d->type + " (" + d->category + ")\n";
        return s;
    }
    if (low.find("unified") != std::string::npos || low.find("monde complet") != std::string::npos) {
        create_unified_world_demo_graph();
        if (out_graph_changed) *out_graph_changed = true;
        return "Loaded Unified Full World Showcase (Terrain + Rivers/Lakes + Biome + City CGA + CyVekyr Nav + GPU Forest).";
    }
    if (low.find("river") != std::string::npos || low.find("rivi") != std::string::npos || low.find("lac") != std::string::npos) {
        auto r1 = append_op("water.hydrology_rivers_lakes", "CopilotRivers");
        auto r2 = append_op("sim.neural_fluid", "CyNFSFluid");
        return r1 + "\n" + r2;
    }
    if (low.find("winter") != std::string::npos || low.find("hiver") != std::string::npos ||
        low.find("snow") != std::string::npos || low.find("neige") != std::string::npos) {
        return append_op("biome.climate_seasons", "WinterSnow", {{"season", int64_t{3}}, {"snow_strength", 1.25}});
    }
    if (low.find("autumn") != std::string::npos || low.find("automne") != std::string::npos) {
        return append_op("biome.climate_seasons", "AutumnBiome", {{"season", int64_t{2}}});
    }
    if (low.find("ruin") != std::string::npos || low.find("destroy") != std::string::npos || low.find("detrui") != std::string::npos) {
        return append_op("physics.fracture_and_destroy", "CyphysRuins");
    }
    if (low.find("cable") != std::string::npos || low.find("catenary") != std::string::npos) {
        auto r1 = append_op("curve.catenary", "StreetWires");
        auto r2 = append_op("curve.sweep", "SweptWires", {{"radius_m", 0.08}});
        return r1 + "\n" + r2;
    }
    if (low.find("ivy") != std::string::npos || low.find("lierre") != std::string::npos) {
        return append_op("foliage.ivy_climb", "FacadeIvy");
    }
    if (low.find("cloth") != std::string::npos || low.find("banner") != std::string::npos || low.find("drapeau") != std::string::npos) {
        return append_op("sim.neural_cloth", "CyNCHBanners");
    }
    if (low.find("crowd") != std::string::npos || low.find("pnj") != std::string::npos || low.find("rig") != std::string::npos) {
        return append_op("rig.populate_smart_objects", "CyKineCrowd");
    }
    if (low.find("meshlet") != std::string::npos) {
        return append_op("mesh.build_meshlets", "CyprismeMeshlets");
    }
    if (low.find("train") != std::string::npos || low.find("cynnl") != std::string::npos) {
        graph_ = graph::Graph{};
        const auto nt = graph_.add_node("ai.train_cynnl_surrogate", registry_, "CyNNLTrainer", 120.0f, 120.0f);
        graph_.set_output_node(nt);
        if (out_graph_changed) *out_graph_changed = true;
        return "Created in-process C++20 CyNNL Training Studio node (#" + std::to_string(nt) + ").";
    }
    if (registry_.find(command)) {
        return append_op(command, command);
    }
    return "Unrecognized Copilot command '" + command + "'. Type 'help' to see available commands or an exact operator type.";
}

graph::EvalContext Session::eval_context() const {
    return graph::EvalContext{&gpu_, &slang_, true};
}

graph::CookReport Session::cook(graph::NodeId target) {
    if (target == 0) {
        return graph_.cook_output(registry_, eval_context());
    }
    return graph_.cook(target, registry_, eval_context());
}

void Session::register_mcp_operations(cymcp::Registry& out_registry) {
    using cymcp::CallContext;
    using cymcp::Error;
    using cymcp::Json;

    out_registry.add({
        "gpu.info",
        "Returns Vulkan GPU device information and Slang compiler status.",
        {{"type", "object"}, {"properties", Json::object()}, {"additionalProperties", false}},
        {{"type", "object"}},
        true,
        [this](const Json&, const CallContext&) {
            const auto& info = gpu_.info();
            return Json{
                {"available", info.available},
                {"device_name", info.device_name},
                {"vulkan_version",
                 std::to_string(info.api_version_major) + "." +
                     std::to_string(info.api_version_minor) + "." +
                     std::to_string(info.api_version_patch)},
                {"vram_mb", static_cast<double>(info.device_local_vram_bytes) / (1024.0 * 1024.0)},
                {"timestamp_period_ns", info.timestamp_period_ns},
                {"slangc", slang_.slangc_path()},
                {"init_error", info.init_error},
            };
        },
    });

    out_registry.add({
        "graph.list_operators",
        "Lists all registered Seedxel procedural operators and their parameter schemas.",
        {{"type", "object"}, {"properties", Json::object()}, {"additionalProperties", false}},
        {{"type", "object"}},
        true,
        [this](const Json&, const CallContext&) {
            Json ops = Json::array();
            for (const auto* def : registry_.list()) {
                Json params = Json::array();
                for (const auto& p : def->params) {
                    Json dp;
                    std::visit([&](const auto& v) { dp = v; }, p.default_value);
                    params.push_back({
                        {"name", p.name},
                        {"label", p.label},
                        {"description", p.description},
                        {"default", dp},
                    });
                }
                ops.push_back({
                    {"type", def->type},
                    {"category", def->category},
                    {"description", def->description},
                    {"inputs", def->input_count},
                    {"outputs", def->output_count},
                    {"params", std::move(params)},
                });
            }
            return Json{{"operators", std::move(ops)}};
        },
    });

    out_registry.add({
        "graph.get",
        "Returns the current Seedxel procedural graph in compact JSON format.",
        {{"type", "object"}, {"properties", Json::object()}, {"additionalProperties", false}},
        {{"type", "object"}},
        true,
        [this](const Json&, const CallContext&) { return graph_.to_json(); },
    });

    out_registry.add({
        "graph.add_node",
        "Adds a new procedural node to the graph and returns its assigned node id.",
        {{"type", "object"},
         {"properties",
          {{"type", {{"type", "string"}}},
           {"name", {{"type", "string"}}},
           {"pos_x", {{"type", "number"}}},
           {"pos_y", {{"type", "number"}}},
           {"params", {{"type", "object"}}}}},
         {"required", {"type"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const std::string type = args.at("type").get<std::string>();
            const std::string name = args.value("name", std::string{});
            const float px = args.value("pos_x", 0.0f);
            const float py = args.value("pos_y", 0.0f);
            const auto id = graph_.add_node(type, registry_, name, px, py);
            if (id == 0) {
                throw Error("InvalidArguments", "Unknown operator type: " + type);
            }
            if (args.contains("params") && args["params"].is_object()) {
                for (const auto& [k, v] : args["params"].items()) {
                    graph_.set_param(id, k, json_to_param_value(v));
                }
            }
            return Json{{"id", id}, {"type", type}};
        },
    });

    out_registry.add({
        "graph.set_param",
        "Sets a parameter value on an existing node.",
        {{"type", "object"},
         {"properties",
          {{"node_id", {{"type", "integer"}}},
           {"param", {{"type", "string"}}},
           {"value", Json::object()}}},
         {"required", {"node_id", "param", "value"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto id = args.at("node_id").get<graph::NodeId>();
            const std::string param = args.at("param").get<std::string>();
            if (!graph_.set_param(id, param, json_to_param_value(args.at("value")))) {
                throw Error("NotFound", "Node not found: " + std::to_string(id));
            }
            return Json{{"ok", true}, {"node_id", id}, {"param", param}};
        },
    });

    out_registry.add({
        "graph.connect",
        "Connects an output port of one node to an input port of another node.",
        {{"type", "object"},
         {"properties",
          {{"from_node", {{"type", "integer"}}},
           {"from_port", {{"type", "integer"}}},
           {"to_node", {{"type", "integer"}}},
           {"to_port", {{"type", "integer"}}}}},
         {"required", {"from_node", "to_node"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            std::string err;
            if (!graph_.connect(args.at("from_node").get<graph::NodeId>(),
                                args.value("from_port", 0u),
                                args.at("to_node").get<graph::NodeId>(),
                                args.value("to_port", 0u),
                                &err)) {
                throw Error("GraphError", err);
            }
            return Json{{"ok", true}};
        },
    });

    out_registry.add({
        "graph.load_json",
        "Replaces the current graph from a full Seedxel JSON graph specification.",
        {{"type", "object"},
         {"properties", {{"graph", {{"type", "object"}}}}},
         {"required", {"graph"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            graph::Graph next;
            std::string err;
            if (!graph::Graph::from_json(args.at("graph"), registry_, next, &err)) {
                throw Error("GraphError", err);
            }
            graph_ = std::move(next);
            return Json{{"ok", true}, {"node_count", graph_.nodes().size()}};
        },
    });

    out_registry.add({
        "graph.cook",
        "Evaluates the procedural graph (with VRAM residency, content-hash caching, and Vulkan GPU acceleration) and returns stats & timing.",
        {{"type", "object"},
         {"properties", {{"target_node", {{"type", "integer"}}}}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto target = args.value("target_node", graph::NodeId{0});
            const auto report = cook(target);
            return cook_report_to_json(report);
        },
    });

    out_registry.add({
        "graph.render_preview",
        "Cooks the graph and writes a shaded/attribute preview PNG (viz_mode: 0=shaded, 1=height, 2=slope, 3=flow, 4=curvature).",
        {{"type", "object"},
         {"properties",
          {{"path", {{"type", "string"}}},
           {"target_node", {{"type", "integer"}}},
           {"viz_mode", {{"type", "integer"}}}}},
         {"required", {"path"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto target = args.value("target_node", graph::NodeId{0});
            const uint32_t viz = args.value("viz_mode", 0u);
            const auto report = cook(target);
            if (!report.ok) {
                throw Error("CookError", report.error);
            }
            uint32_t w = 0, h = 0;
            std::vector<uint8_t> rgba;
            bool used_gpu = false;
            double gpu_ms = 0.0;
            std::string err;
            if (!graph::render_geometry_preview_rgba8(
                    report.output, eval_context(), w, h, rgba, &used_gpu, &gpu_ms, &err, viz)) {
                throw Error("RenderError", err);
            }
            const std::string out_path = args.at("path").get<std::string>();
            if (!write_png_rgba8(out_path, w, h, rgba.data(), &err)) {
                throw Error("FileError", err);
            }
            return Json{
                {"ok", true},
                {"path", out_path},
                {"width", w},
                {"height", h},
                {"viz_mode", viz},
                {"used_gpu", used_gpu},
                {"gpu_ms", gpu_ms},
                {"cook", cook_report_to_json(report)},
            };
        },
    });

    out_registry.add({
        "io.export_exr",
        "Exports a 32-bit float OpenEXR heightfield/mask layer directly compatible with Shaderixel & Unreal.",
        {{"type", "object"},
         {"properties",
          {{"path", {{"type", "string"}}},
           {"layer", {{"type", "string"}}},
           {"target_node", {{"type", "integer"}}}}},
         {"required", {"path"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto target = args.value("target_node", graph::NodeId{0});
            const std::string layer = args.value("layer", std::string("height"));
            const auto report = cook(target);
            if (!report.ok || !report.output.heightfield) {
                throw Error("ExportError", report.ok ? "No heightfield output" : report.error);
            }
            std::string err;
            auto col = graph::resolve_heightfield_cpu(*report.output.heightfield, layer, eval_context(), nullptr, &err);
            if (!col) throw Error("ExportError", err);
            const std::string out_path = args.at("path").get<std::string>();
            if (!io::write_exr_f32(out_path, report.output.heightfield->width, report.output.heightfield->height, col->data(), &err)) {
                throw Error("FileError", err);
            }
            return Json{{"ok", true}, {"path", out_path}, {"layer", layer}};
        },
    });

    out_registry.add({
        "io.export_glb",
        "Exports the current PolyMesh (or triangulated Heightfield) as GLB 2.0 directly compatible with MeshShade & Unreal.",
        {{"type", "object"},
         {"properties",
          {{"path", {{"type", "string"}}},
           {"stride", {{"type", "integer"}}},
           {"target_node", {{"type", "integer"}}}}},
         {"required", {"path"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto target = args.value("target_node", graph::NodeId{0});
            const uint32_t stride = args.value("stride", 2u);
            const auto report = cook(target);
            if (!report.ok) throw Error("CookError", report.error);

            std::shared_ptr<const PolyMesh> mesh = report.output.mesh;
            std::string err;
            if (!mesh && report.output.heightfield) {
                auto col = graph::resolve_heightfield_cpu(*report.output.heightfield, "height", eval_context(), nullptr, &err);
                if (!col) throw Error("ExportError", err);
                mesh = io::heightfield_to_polymesh(*report.output.heightfield, *col, stride);
            }
            if (!mesh) throw Error("ExportError", "No mesh or heightfield to export");
            const std::string out_path = args.at("path").get<std::string>();
            if (!io::write_mesh_glb(out_path, *mesh, &err)) {
                throw Error("FileError", err);
            }
            return Json{
                {"ok", true},
                {"path", out_path},
                {"vertices", mesh->vertex_count()},
                {"triangles", mesh->triangle_count()},
            };
        },
    });

    out_registry.add({
        "world.tiled_cook",
        "Executes the current terrain graph across a seamless multi-tile world with halo cropping and exports World Partition EXR tiles.",
        {{"type", "object"},
         {"properties",
          {{"tiles_x", {{"type", "integer"}}},
           {"tiles_y", {{"type", "integer"}}},
           {"tile_resolution", {{"type", "integer"}}},
           {"halo_cells", {{"type", "integer"}}},
           {"tile_world_size_m", {{"type", "number"}}},
           {"output_dir", {{"type", "string"}}}}},
         {"required", {"output_dir"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            graph::TiledWorldConfig cfg;
            cfg.tiles_x = args.value("tiles_x", 2u);
            cfg.tiles_y = args.value("tiles_y", 2u);
            cfg.tile_resolution = args.value("tile_resolution", 256u);
            cfg.halo_cells = args.value("halo_cells", 16u);
            cfg.tile_world_size_m = args.value("tile_world_size_m", 1024.0f);
            cfg.output_dir = args.at("output_dir").get<std::string>();
            cfg.export_exr = true;

            const auto rep = graph::execute_tiled_world(graph_, registry_, eval_context(), cfg);
            if (!rep.ok) throw Error("TiledCookError", rep.error);
            return Json{
                {"ok", true},
                {"tiles_x", rep.tiles_x},
                {"tiles_y", rep.tiles_y},
                {"tile_resolution", rep.tile_resolution},
                {"total_ms", rep.total_ms},
                {"max_border_seam_error", rep.max_border_seam_error},
                {"manifest_path", rep.manifest_path},
            };
        },
    });

    out_registry.add({
        "graph.render_3d_view",
        "Renders a true 3D perspective Vulkan + Slang screenshot (Lit / World Normals / Depth) headlessly to PNG for visual inspection by AI agents.",
        {{"type", "object"},
         {"properties",
          {{"path", {{"type", "string"}}},
           {"width", {{"type", "integer"}}},
           {"height", {{"type", "integer"}}},
           {"mode", {{"type", "integer"}}},
           {"yaw_rad", {{"type", "number"}}},
           {"pitch_rad", {{"type", "number"}}},
           {"target_node", {{"type", "integer"}}}}},
         {"required", {"path"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto target = args.value("target_node", graph::NodeId{0});
            const auto report = cook(target);
            if (!report.ok) throw Error("CookError", report.error);

            viewport::Render3DOptions opts;
            opts.width = args.value("width", 1024u);
            opts.height = args.value("height", 768u);
            opts.mode = args.value("mode", 0u);
            opts.camera.yaw_rad = args.value("yaw_rad", 0.65f);
            opts.camera.pitch_rad = args.value("pitch_rad", 0.45f);
            opts.auto_frame = true;

            std::vector<uint8_t> rgba;
            const auto st = viewport::Vulkan3DRenderer::render_scene_rgba8(report.output, eval_context(), opts, rgba);
            if (!st.ok) throw Error("Render3DError", st.error);

            std::string err;
            const std::string out_path = args.at("path").get<std::string>();
            if (!write_png_rgba8(out_path, st.width, st.height, rgba.data(), &err)) {
                throw Error("FileError", err);
            }
            return Json{
                {"ok", true},
                {"path", out_path},
                {"width", st.width},
                {"height", st.height},
                {"vertices", st.vertices},
                {"triangles", st.triangles},
                {"instances_submitted", st.instances_submitted},
                {"instances_visible", st.instances_visible},
                {"used_shadows", st.used_shadows},
                {"used_indirect_instancing", st.used_indirect_instancing},
                {"gpu_ms", st.gpu_ms},
                {"mode", opts.mode},
            };
        },
    });
}

} // namespace sx::mcp
