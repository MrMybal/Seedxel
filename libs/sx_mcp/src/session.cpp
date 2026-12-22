#include "sx/mcp/session.hpp"
#include "sx/core/image_io.hpp"
#include "sx/core/paths.hpp"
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

#include <algorithm>
#include <cmath>
#include <filesystem>

namespace sx::mcp {

namespace {

// Replaces the bytes that are not UTF-8, which a JSON document cannot hold.
std::string valid_utf8(const std::string& text) {
    using nlohmann::json;
    return json::parse(json(text).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
}

std::string absolute_utf8(const std::string& path) {
    std::error_code ec;
    const auto absolute = std::filesystem::absolute(path_from_utf8(path), ec);
    return ec ? path : path_to_utf8(absolute);
}

} // namespace

std::size_t standing_building_count(const CityLayout& city) {
    return static_cast<std::size_t>(std::count_if(city.buildings.begin(), city.buildings.end(),
                                                  [](const BuildingSpec& b) { return !b.is_destroyed; }));
}

nlohmann::json cook_report_to_json(const graph::CookReport& report) {
    nlohmann::json j;
    j["ok"] = report.ok;
    j["target_node"] = report.target_node;
    j["total_ms"] = report.total_ms;
    j["pcie_upload_bytes"] = report.total_pcie_upload_bytes;
    j["pcie_download_bytes"] = report.total_pcie_download_bytes;
    if (!report.error.empty()) {
        j["error"] = valid_utf8(report.error);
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
        std::size_t bridges = 0, tunnels = 0, elevated = 0, rail = 0, roundabouts = 0;
        for (const auto& e : report.output.curves->edges) {
            if (e.is_bridge) ++bridges;
            if (e.is_tunnel) ++tunnels;
            if (e.is_elevated) ++elevated;
            if (e.road_class == RoadClass::Rail) ++rail;
        }
        for (const auto& n : report.output.curves->nodes) {
            if (n.is_roundabout) ++roundabouts;
        }
        j["curves"] = {
            {"nodes", report.output.curves->nodes.size()},
            {"edges", report.output.curves->edges.size()},
            {"intersections", report.output.curves->intersection_count()},
            {"bridges", bridges},
            {"tunnels", tunnels},
            {"elevated", elevated},
            {"rail", rail},
            {"roundabouts", roundabouts},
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
            {"districts", report.output.city->districts.size()},
            {"blocks", report.output.city->blocks.size()},
            {"parcels", report.output.city->parcels.size()},
            {"buildings", report.output.city->buildings.size()},
            {"destroyed_buildings", report.output.city->buildings.size() - standing_building_count(*report.output.city)},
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
        auto& metadata = j["metadata"] = nlohmann::json::object();
        for (const auto& [key, value] : report.output.metadata) metadata[key] = valid_utf8(value);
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
    for (const auto* def : registry_.list()) built_in_types_.insert(def->type);
    register_mcp_operations(operations_);
}

Session::~Session() {
    const auto gpu_lock = lock_gpu();
    graph_ = graph::Graph{};
    gpu_.shutdown();
}

std::unique_lock<std::recursive_mutex> Session::lock_gpu() {
    // Never destroyed: a session may outlive the static objects of this library.
    static auto* const mutex = new std::recursive_mutex;
    return std::unique_lock(*mutex);
}

bool Session::ensure_gpu() {
    if (lazy_gpu_ && !gpu_.is_ready()) {
        lazy_gpu_ = false;
        const auto gpu_lock = lock_gpu();
        init_gpu();
    }
    return gpu_.is_ready();
}

bool Session::init_gpu(const std::vector<const char*>& extra_instance_extensions,
                       bool enable_swapchain,
                       std::string* error_out) {
    const auto previous = gpu_.shared_device();
    const bool ok = gpu_.init(extra_instance_extensions, enable_swapchain, error_out);
    // Cached layers on a replaced device would keep that device and its memory alive.
    if (previous && previous != gpu_.shared_device()) graph_.clear_cache();
    return ok;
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
    graph_.set_param(n_city, "max_buildings", int64_t{340}); // Dense downtown skyline, avenues & residential districts
    graph_.set_param(n_city, "lot_spacing_m", 16.5);
    graph_.set_param(n_foliage, "canopy_candidates", int64_t{22000});
    graph_.set_param(n_foliage, "tree_min_radius_m", 5.2);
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
    const auto n_erode   = graph_.add_node("terrain.erode_gpu", registry_, "ErosionGPU", 200.0f, 120.0f);
    const auto n_geo     = graph_.add_node("terrain.geology_strata", registry_, "GeologyStrata", 370.0f, 120.0f);
    const auto n_bedrock = graph_.add_node("terrain.bedrock_erosion_and_waterfalls", registry_, "BedrockAndWaterfalls", 540.0f, 120.0f);
    const auto n_masks   = graph_.add_node("terrain.masks_gpu", registry_, "MasksGPU", 710.0f, 120.0f);
    const auto n_water   = graph_.add_node("water.hydrology_rivers_lakes", registry_, "RiversAndLakes", 880.0f, 120.0f);
    const auto n_biome   = graph_.add_node("biome.climate_seasons", registry_, "AlpineAutumn", 1050.0f, 120.0f);
    const auto n_roads   = graph_.add_node("roads.generate_network", registry_, "TensorRoadNetwork", 1220.0f, 120.0f);
    const auto n_highway = graph_.add_node("roads.generate_highway_and_tunnels", registry_, "ViaductAndTunnels", 1390.0f, 120.0f);
    const auto n_rail    = graph_.add_node("roads.generate_rail_and_quays", registry_, "RailAndQuays", 1560.0f, 120.0f);
    const auto n_grade   = graph_.add_node("roads.grade_terrain", registry_, "GradeTerrain", 1730.0f, 120.0f);
    const auto n_city    = graph_.add_node("city.generate_buildings", registry_, "CityBlocksDistricts", 1900.0f, 120.0f);
    const auto n_cga_g   = graph_.add_node("city.apply_cga_grammar", registry_, "CGAGrammarRules", 2070.0f, 120.0f);
    const auto n_rural   = graph_.add_node("world.generate_countryside", registry_, "CountrysideFieldsPylons", 2240.0f, 120.0f);
    const auto n_nav     = graph_.add_node("nav.build_city_graph", registry_, "CyVekyrNav", 2410.0f, 120.0f);
    const auto n_fol     = graph_.add_node("foliage.ecosystem", registry_, "EcologicalFoliage", 2580.0f, 120.0f);
    const auto n_micro   = graph_.add_node("details.micro_scatter_cm", registry_, "MicroDetailsCM", 2750.0f, 120.0f);
    const auto n_cga     = graph_.add_node("geo.for_each_building", registry_, "CGAPitchedRoofs", 2920.0f, 120.0f);

    graph_.set_param(n_terrain, "amplitude", 125.0);
    graph_.set_param(n_terrain, "ridge_weight", 0.55);
    graph_.set_param(n_geo, "strata_strength", 0.28);
    graph_.set_param(n_water, "river_count", int64_t{2});
    graph_.set_param(n_water, "lake_level_ratio", 0.14);
    graph_.set_param(n_biome, "season", int64_t{2}); // Crisp Alpine Autumn with snowy high peaks
    graph_.set_param(n_highway, "clearance_m", 12.0);
    graph_.set_param(n_highway, "tunnel_cover_m", 5.5);
    graph_.set_param(n_highway, "corridor_z_ratio", 0.26);
    graph_.set_param(n_city, "max_buildings", int64_t{360});
    graph_.set_param(n_city, "lot_spacing_m", 16.5);
    graph_.set_param(n_fol, "canopy_candidates", int64_t{24000});
    graph_.set_param(n_fol, "tree_min_radius_m", 5.2);

    graph_.connect(n_terrain, 0, n_erode, 0);
    graph_.connect(n_erode, 0, n_geo, 0);
    graph_.connect(n_geo, 0, n_bedrock, 0);
    graph_.connect(n_bedrock, 0, n_masks, 0);
    graph_.connect(n_masks, 0, n_water, 0);
    graph_.connect(n_water, 0, n_biome, 0);
    graph_.connect(n_biome, 0, n_roads, 0);
    graph_.connect(n_roads, 0, n_highway, 0);
    graph_.connect(n_highway, 0, n_rail, 0);
    graph_.connect(n_rail, 0, n_grade, 0);
    graph_.connect(n_grade, 0, n_city, 0);
    graph_.connect(n_city, 0, n_cga_g, 0);
    graph_.connect(n_cga_g, 0, n_rural, 0);
    graph_.connect(n_rural, 0, n_nav, 0);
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
        const auto* prev_node = graph_.find_node(graph_.output_node());
        const auto prev = prev_node ? prev_node->id : graph::NodeId{0};
        const float px = prev_node ? prev_node->pos_x + 220.0f : 100.0f;
        const float py = prev_node ? prev_node->pos_y : 120.0f;
        const auto nid = graph_.add_node(op_type, registry_, label, px, py);
        if (nid == 0) return "Unknown operator: " + op_type;
        if (prev != 0) graph_.connect(prev, 0, nid, 0);
        for (const auto& [k, v] : params) graph_.set_param(nid, k, v);
        graph_.set_output_node(nid);
        if (out_graph_changed) *out_graph_changed = true;
        return "Added node #" + std::to_string(nid) + " [" + op_type + "] -> set as output.";
    };

    if (registry_.find(command)) return append_op(command, command);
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
    return "Unrecognized Copilot command '" + command + "'. Type 'help' to see available commands or an exact operator type.";
}

graph::EvalContext Session::eval_context() const {
    return graph::EvalContext{&gpu_, &slang_, true};
}

void Session::edit(const std::function<void()>& change) {
    const auto session_lock = lock();
    history_.push(graph_); // Records what was changed directly through graph() since the last step
    change();
    history_.push(graph_);
}

bool Session::undo() {
    const auto session_lock = lock();
    history_.push(graph_);
    std::string err;
    if (!history_.can_undo()) return false;
    if (!history_.undo(graph_, registry_, &err)) throw cymcp::Error("GraphError", err);
    return true;
}

bool Session::redo() {
    const auto session_lock = lock();
    history_.push(graph_);
    std::string err;
    if (!history_.can_redo()) return false;
    if (!history_.redo(graph_, registry_, &err)) throw cymcp::Error("GraphError", err);
    return true;
}

const graph::NodeInstance& Session::require_node(graph::NodeId id) const {
    const auto* node = graph_.find_node(id);
    if (!node) throw cymcp::Error("NotFound", "Node not found: " + std::to_string(id));
    return *node;
}

graph::ParamValue Session::checked_param(const graph::OperatorDef& def,
                                         const std::string& name,
                                         const nlohmann::json& value) const {
    const auto spec = std::find_if(def.params.begin(), def.params.end(), [&](const auto& p) { return p.name == name; });
    if (spec == def.params.end()) {
        std::string valid;
        for (const auto& p : def.params) valid += (valid.empty() ? "" : ", ") + p.name;
        throw cymcp::Error("InvalidArguments", "Unknown parameter for " + def.type + ": " + name +
                                                   (valid.empty() ? " (it has no parameters)" : " (valid: " + valid + ")"));
    }
    auto expected = [&](const char* what) {
        return cymcp::Error("InvalidArguments", "Parameter " + name + " of " + def.type + " expects " + what + ", not " +
                                                    value.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    };
    if (std::holds_alternative<std::string>(spec->default_value))
        return value.is_string() ? value.get<std::string>() : value.dump(); // Lists and objects: JSON text parameters
    if (std::holds_alternative<bool>(spec->default_value)) {
        if (value.is_boolean()) return value.get<bool>();
        if (value.is_number_integer() && (value == 0 || value == 1)) return value == 1;
        throw expected("true or false");
    }
    if (std::holds_alternative<int64_t>(spec->default_value)) {
        if (value.is_boolean()) return int64_t{value.get<bool>()};
        if (value.is_number_unsigned() && value.get<uint64_t>() > static_cast<uint64_t>(INT64_MAX)) throw expected("an integer");
        if (value.is_number_integer()) return value.get<int64_t>();
        if (value.is_number_float()) {
            const double v = value.get<double>();
            if (std::abs(v) < 9.0e15 && v == std::floor(v)) return static_cast<int64_t>(v);
        }
        throw expected("an integer");
    }
    if (!value.is_number() || !std::isfinite(value.get<double>())) throw expected("a number");
    return value.get<double>();
}

graph::NodeId Session::add_node(const std::string& type,
                                const std::string& name,
                                float pos_x,
                                float pos_y,
                                const nlohmann::json& params) {
    const auto session_lock = lock();
    const auto* def = registry_.find(type);
    if (!def) throw cymcp::Error("InvalidArguments", "Unknown operator type: " + type + " (graph.list_operators lists them)");
    std::vector<std::pair<std::string, graph::ParamValue>> values;
    for (const auto& [key, value] : params.items()) values.emplace_back(key, checked_param(*def, key, value));
    graph::NodeId id = 0;
    edit([&] {
        id = graph_.add_node(type, registry_, name, pos_x, pos_y);
        for (auto& [key, value] : values) graph_.set_param(id, key, std::move(value));
    });
    return id;
}

void Session::remove_node(graph::NodeId id) {
    const auto session_lock = lock();
    require_node(id);
    edit([&] { graph_.remove_node(id); });
}

void Session::connect(graph::NodeId from_node, uint32_t from_port, graph::NodeId to_node, uint32_t to_port) {
    std::string err;
    bool ok = false;
    edit([&] { ok = graph_.connect(from_node, from_port, to_node, to_port, &err); });
    if (!ok) throw cymcp::Error("GraphError", err);
}

bool Session::disconnect(graph::NodeId to_node, uint32_t to_port) {
    const auto session_lock = lock();
    const auto& node = require_node(to_node);
    if (to_port >= node.input_count)
        throw cymcp::Error("InvalidArguments", node.type + " has no input port " + std::to_string(to_port));
    bool removed = false;
    edit([&] { removed = graph_.disconnect(to_node, to_port); });
    return removed;
}

void Session::set_param(graph::NodeId id, const std::string& name, const nlohmann::json& value) {
    const auto session_lock = lock();
    const auto& node = require_node(id);
    const auto* def = registry_.find(node.type);
    if (!def) throw cymcp::Error("NotFound", "Unknown operator type: " + node.type);
    auto checked = checked_param(*def, name, value);
    edit([&] { graph_.set_param(id, name, std::move(checked)); });
}

void Session::set_output_node(graph::NodeId id) {
    const auto session_lock = lock();
    if (id != 0) require_node(id);
    edit([&] { graph_.set_output_node(id); });
}

void Session::load_graph(const nlohmann::json& graph) {
    const auto session_lock = lock();
    graph::Graph next;
    std::string err;
    if (!graph::Graph::from_json(graph, registry_, next, &err)) throw cymcp::Error("GraphError", err);
    edit([&] {
        next.adopt_cache(graph_);
        graph_ = std::move(next);
    });
}

bool Session::cook_uses_gpu(graph::NodeId target) const {
    std::set<graph::NodeId> upstream;
    std::vector<graph::NodeId> pending{target == 0 ? graph_.output_node() : target};
    while (!pending.empty()) {
        const auto id = pending.back();
        pending.pop_back();
        const auto* node = graph_.find_node(id);
        if (!node || !upstream.insert(id).second) continue;
        if (node->type == "terrain.generate_gpu") {
            if (graph::param_bool(*node, "prefer_gpu", true)) return true;
        } else if (node->type == "terrain.erode_gpu" || node->type == "terrain.masks_gpu" ||
                   node->type == "slang.wrangle_heightfield" || node->type.starts_with("ai.") ||
                   !built_in_types_.contains(node->type)) {
            // ai.* operators and digital assets cook graphs of their own, which may use any of the others.
            return true;
        }
        for (const auto& link : graph_.links())
            if (link.to_node == id) pending.push_back(link.from_node);
    }
    return false;
}

graph::CookReport Session::cook(graph::NodeId target) {
    const auto session_lock = lock();
    if (lazy_gpu_ && cook_uses_gpu(target)) ensure_gpu();
    std::unique_lock<std::recursive_mutex> gpu_lock;
    if (gpu_.is_ready()) gpu_lock = lock_gpu();
    if (target == 0) {
        return graph_.cook_output(registry_, eval_context());
    }
    return graph_.cook(target, registry_, eval_context());
}

void Session::add_operation(cymcp::Registry& out_registry, cymcp::Operation operation) {
    operation.handler = [this, handler = std::move(operation.handler)](const cymcp::Json& args, const cymcp::CallContext& ctx) {
        const auto session_lock = lock();
        return handler(args, ctx);
    };
    out_registry.add(std::move(operation));
}

void Session::register_mcp_operations(cymcp::Registry& out_registry) {
    using cymcp::CallContext;
    using cymcp::Error;
    using cymcp::Json;
    const auto add = [&](cymcp::Operation operation) { add_operation(out_registry, std::move(operation)); };
    const Json node_id{{"type", "integer"}, {"minimum", 1}};
    const Json target_node{{"type", "integer"}, {"minimum", 0}};
    const Json port{{"type", "integer"}, {"minimum", 0}, {"maximum", 255}};

    add({
        "gpu.info",
        "Returns Vulkan GPU device information and Slang compiler status.",
        {{"type", "object"}, {"properties", Json::object()}, {"additionalProperties", false}},
        {{"type", "object"}},
        true,
        [this](const Json&, const CallContext&) {
            ensure_gpu();
            const auto& info = gpu_.info();
            return Json{
                {"available", info.available},
                {"cyveyl_available", viewport::Vulkan3DRenderer::is_cyveyl_available()},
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

    add({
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
                        {"type", dp.is_number_integer() ? "integer" : dp.type_name()},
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

    add({
        "graph.get",
        "Returns the current Seedxel procedural graph in compact JSON format.",
        {{"type", "object"}, {"properties", Json::object()}, {"additionalProperties", false}},
        {{"type", "object"}},
        true,
        [this](const Json&, const CallContext&) { return graph_.to_json(); },
    });

    add({
        "graph.reset",
        "Replace the graph with an empty graph or a built-in scene. graph.undo brings the previous graph back.",
        {{"type", "object"}, {"properties", {
            {"scene", {{"type", "string"}, {"enum", {"empty", "terrain", "world", "city", "sdf", "unified"}}}}
        }}, {"required", {"scene"}}, {"additionalProperties", false}},
        {{"type", "object"}}, false,
        [this](const Json& args, const CallContext&) {
            const auto scene = args.at("scene").get<std::string>();
            edit([&] {
                if (scene == "unified") create_unified_world_demo_graph();
                else if (scene == "city") create_city_demo_graph();
                else if (scene == "world") create_world_demo_graph();
                else if (scene == "sdf") create_sdf_demo_graph();
                else if (scene == "terrain") create_demo_graph();
                else graph_ = graph::Graph{};
            });
            return Json{{"nodes", graph_.nodes().size()}, {"output_node", graph_.output_node()}};
        },
    });

    add({
        "graph.set_output",
        "Select the default node for cooking, preview and export.",
        {{"type", "object"}, {"properties", {{"node_id", node_id}}},
         {"required", {"node_id"}}, {"additionalProperties", false}},
        {{"type", "object"}}, false,
        [this](const Json& args, const CallContext&) {
            const auto id = args.at("node_id").get<graph::NodeId>();
            set_output_node(id);
            return Json{{"output_node", id}};
        },
    });

    add({
        "graph.command",
        "Run a Studio copilot command (English or French). Use help for commands. May replace the graph.",
        {{"type", "object"}, {"properties", {{"command", {{"type", "string"}}}}},
         {"required", {"command"}}, {"additionalProperties", false}},
        {{"type", "object"}}, false,
        [this](const Json& args, const CallContext&) {
            bool changed = false;
            std::string message;
            edit([&] { message = execute_copilot_command(args.at("command").get<std::string>(), &changed); });
            return Json{{"message", message}, {"changed", changed}, {"output_node", graph_.output_node()}};
        },
    });

    add({
        "graph.add_node",
        "Add a node and select it as output. Use graph.list_operators for valid parameters. JSON parameters accept arrays or objects.",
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
            const auto id = add_node(type, args.value("name", std::string{}), args.value("pos_x", 0.0f),
                                     args.value("pos_y", 0.0f), args.value("params", Json::object()));
            return Json{{"id", id}, {"type", type}};
        },
    });

    add({
        "graph.set_param",
        "Sets a parameter value on an existing node. An unknown name is refused with the list of valid ones.",
        {{"type", "object"},
         {"properties",
          {{"node_id", node_id},
           {"param", {{"type", "string"}}},
           {"value", Json::object()}}},
         {"required", {"node_id", "param", "value"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto id = args.at("node_id").get<graph::NodeId>();
            const std::string param = args.at("param").get<std::string>();
            set_param(id, param, args.at("value"));
            return Json{{"ok", true}, {"node_id", id}, {"param", param}};
        },
    });

    add({
        "graph.connect",
        "Connects an output port of one node to an input port of another node.",
        {{"type", "object"},
         {"properties",
          {{"from_node", node_id}, {"from_port", port}, {"to_node", node_id}, {"to_port", port}}},
         {"required", {"from_node", "to_node"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            connect(args.at("from_node").get<graph::NodeId>(), args.value("from_port", 0u),
                    args.at("to_node").get<graph::NodeId>(), args.value("to_port", 0u));
            return Json{{"ok", true}};
        },
    });

    add({
        "graph.disconnect",
        "Removes the link that arrives at an input port of a node.",
        {{"type", "object"}, {"properties", {{"to_node", node_id}, {"to_port", port}}},
         {"required", {"to_node"}}, {"additionalProperties", false}},
        {{"type", "object"}}, false,
        [this](const Json& args, const CallContext&) {
            const auto id = args.at("to_node").get<graph::NodeId>();
            const auto to_port = args.value("to_port", 0u);
            if (!disconnect(id, to_port))
                throw Error("GraphError", "Nothing is connected to input " + std::to_string(to_port) + " of node " + std::to_string(id));
            return Json{{"ok", true}};
        },
    });

    add({
        "graph.remove_node",
        "Removes a node and its links. When it was the output, the most recent remaining node becomes the output.",
        {{"type", "object"}, {"properties", {{"node_id", node_id}}}, {"required", {"node_id"}}, {"additionalProperties", false}},
        {{"type", "object"}}, false,
        [this](const Json& args, const CallContext&) {
            remove_node(args.at("node_id").get<graph::NodeId>());
            return Json{{"ok", true}, {"nodes", graph_.nodes().size()}, {"output_node", graph_.output_node()}};
        },
    });

    for (const bool forward : {false, true}) {
        add({
            forward ? "graph.redo" : "graph.undo",
            forward ? "Reapplies the last graph edit cancelled by graph.undo."
                    : "Cancels the last graph edit (nodes, links, parameters, output, reset, load or command).",
            {{"type", "object"}, {"properties", Json::object()}, {"additionalProperties", false}},
            {{"type", "object"}}, false,
            [this, forward](const Json&, const CallContext&) {
                const bool changed = forward ? redo() : undo();
                return Json{{"changed", changed}, {"can_undo", can_undo()}, {"can_redo", can_redo()},
                            {"nodes", graph_.nodes().size()}, {"output_node", graph_.output_node()}};
            },
        });
    }

    add({
        "graph.load_json",
        "Replaces the current graph from a full Seedxel JSON graph specification.",
        {{"type", "object"},
         {"properties", {{"graph", {{"type", "object"}}}}},
         {"required", {"graph"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            load_graph(args.at("graph"));
            return Json{{"ok", true}, {"node_count", graph_.nodes().size()}};
        },
    });

    add({
        "graph.cook",
        "Evaluates the procedural graph (with VRAM residency, content-hash caching, and Vulkan GPU acceleration) and returns stats & timing.",
        {{"type", "object"},
         {"properties", {{"target_node", target_node}}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto target = args.value("target_node", graph::NodeId{0});
            const auto report = cook(target);
            return cook_report_to_json(report);
        },
    });

    add({
        "graph.render_preview",
        "Cooks the graph and writes a shaded/attribute preview PNG (viz_mode: 0=shaded, 1=height, 2=slope, 3=flow, 4=curvature).",
        {{"type", "object"},
         {"properties",
          {{"path", {{"type", "string"}}},
           {"target_node", target_node},
           {"viz_mode", {{"type", "integer"}, {"minimum", 0}, {"maximum", 4}}}}},
         {"required", {"path"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto target = args.value("target_node", graph::NodeId{0});
            const uint32_t viz = args.value("viz_mode", 0u);
            ensure_gpu();
            const auto gpu_lock = lock_gpu();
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

    add({
        "io.export_exr",
        "Exports a 32-bit float OpenEXR heightfield/mask layer directly compatible with Shaderixel & Unreal.",
        {{"type", "object"},
         {"properties",
          {{"path", {{"type", "string"}}},
           {"layer", {{"type", "string"}}},
           {"target_node", target_node}}},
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

    add({
        "io.export_glb",
        "Exports the current mesh, or the heightfield as triangles sampled every `stride` cells, as GLB 2.0. "
        "include_instances also exports trees, rocks and props as one node per instance sharing its prototype's mesh; "
        "it defaults to true when the output holds nothing else. instances_skipped reports those left out.",
        {{"type", "object"},
         {"properties",
          {{"path", {{"type", "string"}}},
           {"stride", {{"type", "integer"}, {"minimum", 1}, {"maximum", 1024}}},
           {"include_instances", {{"type", "boolean"}}},
           {"target_node", target_node}}},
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
            const auto& instances = report.output.instances;
            const std::size_t instance_count = instances ? instances->count() : 0;
            if (!mesh && instance_count == 0) throw Error("ExportError", "No mesh, heightfield or instances to export");
            const bool with_instances = instance_count > 0 && args.value("include_instances", !mesh);
            if (!mesh && !with_instances) throw Error("ExportError", "The output holds only instances: set include_instances");
            const std::string out_path = args.at("path").get<std::string>();
            const bool written = with_instances ? io::write_instanced_glb(out_path, mesh.get(), *instances, &err)
                                                : io::write_mesh_glb(out_path, *mesh, &err);
            if (!written) throw Error("FileError", err);
            Json result{
                {"ok", true},
                {"path", out_path},
                {"vertices", mesh ? mesh->vertex_count() : 0},
                {"triangles", mesh ? mesh->triangle_count() : 0},
                {"instances", with_instances ? instance_count : 0},
            };
            if (!with_instances && instance_count > 0) result["instances_skipped"] = instance_count;
            return result;
        },
    });

    add({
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
            // Read as signed and range-check here: a negative or huge JSON integer must not wrap into a
            // plausible-looking uint32 (execute_tiled_world re-validates the combined limits).
            auto read_u32 = [&args](const char* key, int64_t fallback, int64_t lo, int64_t hi) -> uint32_t {
                const int64_t v = args.value(key, fallback);
                if (v < lo || v > hi) {
                    throw Error("TiledCookError", std::string(key) + " must be between " + std::to_string(lo) +
                                                  " and " + std::to_string(hi));
                }
                return static_cast<uint32_t>(v);
            };
            cfg.tiles_x = read_u32("tiles_x", 2, 1, 256);
            cfg.tiles_y = read_u32("tiles_y", 2, 1, 256);
            cfg.tile_resolution = read_u32("tile_resolution", 256, 16, 4096);
            cfg.halo_cells = read_u32("halo_cells", 16, 0, 2040);
            cfg.tile_world_size_m = args.value("tile_world_size_m", 1024.0f);
            cfg.output_dir = args.at("output_dir").get<std::string>();
            cfg.export_exr = true;

            ensure_gpu();
            const auto gpu_lock = lock_gpu();
            const auto rep = graph::execute_tiled_world(graph_, registry_, eval_context(), cfg);
            if (!rep.ok) throw Error("TiledCookError", rep.error);
            return Json{
                {"ok", true},
                {"tiles_x", rep.tiles_x},
                {"tiles_y", rep.tiles_y},
                {"tile_resolution", rep.tile_resolution},
                {"effective_halo_cells", rep.effective_halo_cells},
                {"total_ms", rep.total_ms},
                {"max_border_seam_error", rep.max_border_seam_error},
                {"manifest_path", rep.manifest_path},
            };
        },
    });

    add({
        "live_link.control",
        "Start the local Unreal Live Link server (port 47821, or 0 for an available port), poll clients or stop.",
        {{"type", "object"}, {"properties", {
            {"action", {{"type", "string"}, {"enum", {"start", "poll", "stop"}}}},
            {"port", {{"type", "integer"}, {"minimum", 0}, {"maximum", 65535}}}
        }}, {"required", {"action"}}, {"additionalProperties", false}},
        {{"type", "object"}}, false,
        [this](const Json& args, const CallContext&) {
            const auto action = args.at("action").get<std::string>();
            if (action == "start") {
                std::string err;
                if (live_link_.is_running()) throw Error("LiveLinkError", "Server already started");
                if (!live_link_.start(args.value("port", uint16_t{47821}), &err))
                    throw Error("LiveLinkError", err);
            } else if (action == "stop") {
                live_link_.stop();
            } else {
                live_link_.poll(this);
            }
            return Json{{"running", live_link_.is_running()}, {"port", live_link_.bound_port()},
                        {"clients", live_link_.client_count()}};
        },
    });

    add({
        "io.inspect_scene_glb",
        "List named material slots, textures and embedded images in a binary glTF scene before import.",
        {{"type", "object"}, {"properties", {{"path", {{"type", "string"}, {"minLength", 1}}}}},
         {"required", {"path"}}, {"additionalProperties", false}},
        {{"type", "object"}}, true,
        [](const Json& args, const CallContext&) {
            io::GlbSceneInfo info;
            std::string err;
            if (!io::inspect_scene_glb(args.at("path").get<std::string>(), info, &err))
                throw Error("FileError", err);
            return Json{{"material_slots", info.material_slots}, {"textures", info.textures},
                        {"embedded_images", info.embedded_images}};
        },
    });

    add({
        "io.export_scene_glb",
        "Export the complete viewport scene without a screenshot. Set publish to notify connected Live Link clients.",
        {{"type", "object"}, {"properties", {
            {"target_node", target_node},
            {"path", {{"type", "string"}, {"minLength", 1}}},
            {"terrain_stride", {{"type", "integer"}, {"minimum", 1}, {"maximum", 1024}}},
            {"publish", {{"type", "boolean"}}},
            {"scene_name", {{"type", "string"}}}
        }}, {"required", {"path"}}, {"additionalProperties", false}},
        {{"type", "object"}}, false,
        [this](const Json& args, const CallContext&) {
            const bool publish = args.value("publish", false);
            if (publish && !live_link_.is_running()) throw Error("LiveLinkError", "Start Live Link before publishing");
            const auto path = args.at("path").get<std::string>();
            const auto report = cook(args.value("target_node", graph::NodeId{0}));
            if (!report.ok) throw Error("CookError", report.error);
            std::size_t vertices = 0, triangles = 0;
            std::string err;
            const auto gpu_lock = lock_gpu();
            if (!viewport::Vulkan3DRenderer::export_scene_glb(report.output, eval_context(), path,
                    args.value("terrain_stride", 2u), &vertices, &triangles, &err)) throw Error("FileError", err);
            Json result{{"ok", true}, {"path", path}, {"vertices", vertices}, {"triangles", triangles}};
            if (publish) {
                live_link_.poll(this);
                LiveLinkSceneUpdate update;
                update.revision = ++revision_;
                update.scene_name = args.value("scene_name", path_to_utf8(path_from_utf8(path).stem()));
                update.glb_path = absolute_utf8(path);
                update.triangles = triangles;
                if (report.output.city) update.buildings = standing_building_count(*report.output.city);
                if (report.output.instances) update.instances = report.output.instances->count();
                if (report.output.game_package && !report.output.game_package->manifest_path.empty())
                    update.world_package_path = absolute_utf8(report.output.game_package->manifest_path);
                result["delivered"] = live_link_.broadcast_scene_update(update);
                result["revision"] = update.revision;
            }
            return result;
        },
    });

    add({
        "graph.render_3d_view",
        "Render a PNG via Cyveyl or native Vulkan. Set auto_frame=false for manual target and distance. Time of day is 0 for day, 1 for sunset or 2 for night. Inspect backend and used_camera in the result.",
        {{"type", "object"},
         {"properties",
          {{"path", {{"type", "string"}}},
           {"width", {{"type", "integer"}, {"minimum", 1}, {"maximum", 8192}}},
           {"height", {{"type", "integer"}, {"minimum", 1}, {"maximum", 8192}}},
           {"mode", {{"type", "integer"}, {"minimum", 0}, {"maximum", 2}}},
           {"backend", {{"type", "string"}, {"enum", {"auto", "native", "cyveyl"}}}},
           {"cyveyl_mode", {{"type", "string"}, {"enum", {"raster_pure", "raster_forward", "hybrid",
                                                           "pathtrace_realtime", "pathtrace_offline"}}}},
           {"pathtrace_spp", {{"type", "integer"}, {"minimum", 1}, {"maximum", 4096}}},
           {"volumetric_fog", {{"type", "boolean"}}},
           {"volumetric_clouds", {{"type", "boolean"}}},
           {"yaw_rad", {{"type", "number"}}},
           {"pitch_rad", {{"type", "number"}}},
           {"enable_ddgi", {{"type", "boolean"}}},
           {"enable_shadows", {{"type", "boolean"}}},
           {"shadow_map_size", {{"type", "integer"}, {"minimum", 1}, {"maximum", 8192}}},
           {"terrain_stride", {{"type", "integer"}, {"minimum", 1}, {"maximum", 1024}}},
           {"auto_frame", {{"type", "boolean"}}},
           {"target_x", {{"type", "number"}}},
           {"target_y", {{"type", "number"}}},
           {"target_z", {{"type", "number"}}},
           {"target_y_bias", {{"type", "number"}}},
           {"distance", {{"type", "number"}, {"exclusiveMinimum", 0}}},
           {"distance_scale", {{"type", "number"}, {"exclusiveMinimum", 0}}},
           {"fov_deg", {{"type", "number"}, {"exclusiveMinimum", 0}, {"exclusiveMaximum", 180}}},
           {"near_plane", {{"type", "number"}, {"exclusiveMinimum", 0}}},
           {"far_plane", {{"type", "number"}, {"exclusiveMinimum", 0}}},
           {"time_of_day", {{"type", "integer"}, {"minimum", 0}, {"maximum", 2}}},
           {"rain_wetness", {{"type", "number"}, {"minimum", 0}, {"maximum", 1}}},
           {"section_height_m", {{"type", "number"}, {"minimum", 0}, {"description", "Hides everything above this height and shows the rooms below, counted from the lowest ground floor; 0 = off"}}},
           {"wind_strength", {{"type", "number"}, {"minimum", 0}, {"maximum", 2}, {"description", "0 = still, 1 = strong breeze, 2 = storm; native renderer"}}},
           {"wind_direction_deg", {{"type", "number"}, {"description", "Where the wind blows to: 0 = +X, 90 = +Z"}}},
           {"wind_time_s", {{"type", "number"}, {"minimum", 0}}},
           {"export_glb", {{"type", "string"}}},
           {"target_node", target_node}}},
         {"required", {"path"}},
         {"additionalProperties", false}},
        {{"type", "object"}},
        false,
        [this](const Json& args, const CallContext&) {
            const auto target = args.value("target_node", graph::NodeId{0});
            ensure_gpu();
            const auto gpu_lock = lock_gpu();
            const auto report = cook(target);
            if (!report.ok) throw Error("CookError", report.error);

            viewport::Render3DOptions opts;
            opts.width = args.value("width", 1024u);
            opts.height = args.value("height", 768u);
            opts.mode = args.value("mode", 0u);
            const std::string backend_s = args.value("backend", std::string("auto"));
            if (backend_s == "cyveyl") opts.backend = viewport::RenderBackend::Cyveyl;
            else if (backend_s == "native") opts.backend = viewport::RenderBackend::NativeVulkan;
            else opts.backend = viewport::RenderBackend::Auto;

            const std::string cmode = args.value("cyveyl_mode", std::string("raster_pure"));
            if (cmode == "raster_forward") opts.cyveyl_mode = viewport::CyveylMode::RasterForward;
            else if (cmode == "hybrid") opts.cyveyl_mode = viewport::CyveylMode::Hybrid;
            else if (cmode == "pathtrace_realtime") opts.cyveyl_mode = viewport::CyveylMode::PathTraceRealtime;
            else if (cmode == "pathtrace_offline") opts.cyveyl_mode = viewport::CyveylMode::PathTraceOffline;
            else opts.cyveyl_mode = viewport::CyveylMode::RasterPure;

            opts.pathtrace_spp = args.value("pathtrace_spp", 8u);
            opts.enable_volumetric_fog = args.value("volumetric_fog", false);
            opts.enable_volumetric_clouds = args.value("volumetric_clouds", false);
            opts.camera.yaw_rad = args.value("yaw_rad", 0.65f);
            opts.camera.pitch_rad = args.value("pitch_rad", 0.45f);
            opts.distance_scale = args.value("distance_scale", 1.0f);
            opts.time_of_day = args.value("time_of_day", 0u);
            opts.rain_wetness = args.value("rain_wetness", 0.0f);
            opts.section_height_m = args.value("section_height_m", 0.0f);
            opts.wind_strength = args.value("wind_strength", 0.0f);
            opts.wind_direction_deg = args.value("wind_direction_deg", 0.0f);
            opts.wind_time_s = args.value("wind_time_s", 0.0f);
            opts.enable_ddgi = args.value("enable_ddgi", opts.enable_ddgi);
            opts.enable_shadows = args.value("enable_shadows", opts.enable_shadows);
            opts.shadow_map_size = args.value("shadow_map_size", opts.shadow_map_size);
            opts.terrain_stride = args.value("terrain_stride", opts.terrain_stride);
            opts.auto_frame = args.value("auto_frame", true);
            opts.target_y_bias = args.value("target_y_bias", 0.0f);
            auto& camera = opts.camera;
            camera.target.x = args.value("target_x", camera.target.x);
            camera.target.y = args.value("target_y", camera.target.y);
            camera.target.z = args.value("target_z", camera.target.z);
            camera.distance = args.value("distance", camera.distance);
            camera.fov_deg = args.value("fov_deg", camera.fov_deg);
            camera.near_plane = args.value("near_plane", camera.near_plane);
            camera.far_plane = args.value("far_plane", camera.far_plane);
            if (camera.near_plane >= camera.far_plane)
                throw Error("InvalidArguments", "near_plane must be smaller than far_plane");

            std::vector<uint8_t> rgba;
            const auto st = viewport::Vulkan3DRenderer::render_scene_rgba8(report.output, eval_context(), opts, rgba);
            if (!st.ok) throw Error("Render3DError", st.error);

            std::string err;
            const std::string out_path = args.at("path").get<std::string>();
            if (!write_png_rgba8(out_path, st.width, st.height, rgba.data(), &err)) {
                throw Error("FileError", err);
            }
            Json res{
                {"ok", true},
                {"path", out_path},
                {"width", st.width},
                {"height", st.height},
                {"backend", st.backend_name},
                {"cache_hit", st.cache_hit},
                {"bound_pbr_textures", st.bound_pbr_textures},
                {"used_camera", {
                    {"target", {st.used_camera.target.x, st.used_camera.target.y, st.used_camera.target.z}},
                    {"distance", st.used_camera.distance}, {"fov_deg", st.used_camera.fov_deg},
                    {"yaw_rad", st.used_camera.yaw_rad}, {"pitch_rad", st.used_camera.pitch_rad},
                    {"near_plane", st.used_camera.near_plane}, {"far_plane", st.used_camera.far_plane},
                }},
                {"used_cyveyl", st.used_cyveyl},
                {"cyveyl_mode", st.cyveyl_mode_name},
                {"used_ray_tracing", st.used_ray_tracing},
                {"cyprisme_meshlets", st.cyprisme_meshlets},
                {"vertices", st.vertices},
                {"triangles", st.triangles},
                {"instances_submitted", st.instances_submitted},
                {"instances_visible", st.instances_visible},
                {"used_shadows", st.used_shadows},
                {"used_indirect_instancing", st.used_indirect_instancing},
                {"gpu_ms", st.gpu_ms},
                {"mode", opts.mode},
                {"time_of_day", opts.time_of_day},
                {"rain_wetness", opts.rain_wetness},
            };
            const std::string glb_out = args.value("export_glb", std::string{});
            if (!glb_out.empty()) {
                std::size_t gv = 0, gt = 0;
                if (!viewport::Vulkan3DRenderer::export_scene_glb(report.output, eval_context(), glb_out, args.value("terrain_stride", 2u), &gv, &gt, &err)) {
                    throw Error("FileError", err);
                }
                res["exported_glb"] = {{"path", glb_out}, {"vertices", gv}, {"triangles", gt}};
            }
            return res;
        },
    });

    register_scene_data_operations(out_registry);
}

} // namespace sx::mcp
