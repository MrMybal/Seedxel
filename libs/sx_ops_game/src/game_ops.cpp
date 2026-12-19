#include "sx/ops/game_ops.hpp"
#include "sx/io/exchange.hpp"

#include <nlohmann/json.hpp>

#ifdef SEEDXEL_HAS_CYPRISM
#include <cyprisme/cook/MeshCleaner.h>
#include <cyprisme/cook/MeshletBuilder.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace sx::ops {

namespace {

const char* layer_name_str(StreamingLayer l) {
    switch (l) {
        case StreamingLayer::L0_Macro: return "L0_Macro";
        case StreamingLayer::L1_Meso: return "L1_Meso";
        case StreamingLayer::L2_Near: return "L2_Near";
        case StreamingLayer::L3_Interior: return "L3_Interior";
        case StreamingLayer::L4_MicroCm: return "L4_MicroCm";
    }
    return "L1_Meso";
}

// Instance prototypes are looked up by id (the id normally equals the index in the prototype table).
const InstancePrototype* find_instance_prototype(const InstanceSet& inst, uint32_t pid) {
    if (pid < inst.prototypes.size() && inst.prototypes[pid].id == pid) return &inst.prototypes[pid];
    for (const auto& p : inst.prototypes) {
        if (p.id == pid) return &p;
    }
    return nullptr;
}

// Instance families by prototype stratum: 0 = canopy trees, 1-2 = shrubs / ground cover / rocks,
// >= 3 (or category "modular_piece") = architectural kit modules appended by city.assemble_modular_kit.
enum class InstanceFamily { Canopy, Near, ModularKit };

InstanceFamily classify_instance(const InstanceSet& inst, uint32_t pid) {
    const InstancePrototype* proto = find_instance_prototype(inst, pid);
    if (!proto) return InstanceFamily::Near;
    if (proto->stratum >= 3u || proto->category == "modular_piece") return InstanceFamily::ModularKit;
    return proto->stratum == 0u ? InstanceFamily::Canopy : InstanceFamily::Near;
}

bool is_finite_xz(const Vec3f& p) {
    return std::isfinite(p.x) && std::isfinite(p.z);
}

// A name that is used as a file name inside an export directory must not be able to leave it.
bool is_plain_file_name(const std::string& name) {
    if (name.empty() || name == "." || name == "..") return false;
    for (const char ch : name) {
        if (ch == '/' || ch == '\\' || ch == ':' || static_cast<unsigned char>(ch) < 0x20u) return false;
    }
    return name.find("..") == std::string::npos;
}

// Layer names become file names: keep letters, digits, '_' and '-' only.
std::string safe_file_stem(const std::string& name) {
    std::string out;
    out.reserve(name.size());
    for (const char ch : name) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
        out.push_back(ok ? ch : '_');
    }
    return out.empty() ? std::string("layer") : out;
}

struct CellKey {
    StreamingLayer layer;
    int32_t cx;
    int32_t cz;
    uint32_t bldg_id;
    bool operator<(const CellKey& o) const {
        return std::tie(layer, cx, cz, bldg_id) < std::tie(o.layer, o.cx, o.cz, o.bldg_id);
    }
};

} // namespace

void register_game_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    // 1. game.segment_world (Optional size-coherent streaming segmentation L0->L4 + simplified colliders + optional budget check)
    registry.register_op({
        "game.segment_world",
        "GameExport",
        "Optionally segments world data by object scale into streaming layers (L0 Macro -> L1 Meso/Exteriors -> L2 Near -> L3 Portal Interiors -> L4 Micro cm), builds simplified colliders, and evaluates optional per-cell budgets.",
        1,
        1,
        {
            {"l1_cell_size_m", "L1 Meso Cell (m)", "Streaming cell size for buildings & canopy trees", 128.0},
            {"l2_cell_size_m", "L2 Near Cell (m)", "Streaming cell size for street props, shrubs & rocks", 32.0},
            {"l4_cell_size_m", "L4 Micro Cell (m)", "Streaming cell size for cm micro-details", 16.0},
            {"micro_strategy", "Micro-Detail Mode", "runtime_mask (lightweight) or cells (baked HISM cells)", std::string("runtime_mask")},
            {"enable_budget_check", "Check Cell Budgets", "Optional budget analyzer flagging heavy streaming cells", true},
            {"max_instances_per_cell", "Max Instances / Cell", "Optional budget threshold per cell", int64_t{4000}},
            {"max_vram_mb_per_cell", "Max VRAM / Cell (MB)", "Optional VRAM estimate threshold per cell", 128.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty()) {
                res.error = "game.segment_world requires world data on input 0";
                return res;
            }
            const auto& in = inputs[0];

            const float l1_sz = static_cast<float>(std::clamp(param_f64(node, "l1_cell_size_m", 128.0), 32.0, 512.0));
            const float l2_sz = static_cast<float>(std::clamp(param_f64(node, "l2_cell_size_m", 32.0), 8.0, 128.0));
            const float l4_sz = static_cast<float>(std::clamp(param_f64(node, "l4_cell_size_m", 16.0), 4.0, 64.0));
            const std::string micro_strat = param_str(node, "micro_strategy", "runtime_mask");
            const bool check_budget = param_bool(node, "enable_budget_check", true);
            const std::size_t max_inst = static_cast<std::size_t>(std::max<int64_t>(100, param_i64(node, "max_instances_per_cell", 4000)));
            const float max_vram = static_cast<float>(std::max(8.0, param_f64(node, "max_vram_mb_per_cell", 128.0)));

            auto pkg = std::make_shared<GameWorldPackage>();
            pkg->budget_enabled = check_budget;
            pkg->micro_strategy = micro_strat;

            std::map<CellKey, StreamingCell> cell_map;
            auto get_cell = [&](StreamingLayer layer, float wx, float wz, float cell_sz, float cull_d,
                                const std::string& data_layer, uint32_t bldg_id = 0) -> StreamingCell& {
                const int32_t cx = (bldg_id > 0) ? 0 : static_cast<int32_t>(std::floor(wx / cell_sz));
                const int32_t cz = (bldg_id > 0) ? 0 : static_cast<int32_t>(std::floor(wz / cell_sz));
                CellKey key{layer, cx, cz, bldg_id};
                auto it = cell_map.find(key);
                if (it == cell_map.end()) {
                    StreamingCell c;
                    c.layer = layer;
                    c.cell_x = cx;
                    c.cell_z = cz;
                    c.building_id = bldg_id;
                    c.cell_size_m = cell_sz;
                    c.cull_distance_m = cull_d;
                    c.data_layer = data_layer;
                    it = cell_map.emplace(key, std::move(c)).first;
                }
                return it->second;
            };

            // L0 Macro: Terrain & Highway backbone
            if (in.heightfield && !in.heightfield->empty()) {
                auto& c0 = get_cell(StreamingLayer::L0_Macro, 0.0f, 0.0f, 512.0f, 4000.0f, "DL_World_MacroTerrain");
                c0.instance_count += 1;
                c0.unique_meshes += 1;
                c0.estimated_triangles += static_cast<std::size_t>(in.heightfield->width - 1) * (in.heightfield->height - 1) * 2;
                c0.estimated_vram_mb += 16.0f;
                c0.bounds.expand({0.0f, 0.0f, 0.0f});
                c0.bounds.expand({in.heightfield->world_size_x, 200.0f, in.heightfield->world_size_z});
            }

            // L1 Meso (Building Exteriors) + L3 Interior (Portal-Gated per Building) + Simplified Box Colliders!
            if (in.city && !in.city->empty()) {
                pkg->total_buildings = in.city->buildings.size();
                for (const auto& b : in.city->buildings) {
                    const float total_h = static_cast<float>(b.floors) * b.floor_height_m;
                    // Merged simplified physics box collider per building shell (replaces hundreds of wall colliders!)
                    // The box covers what the building really occupies: the polygonal footprint (oriented bounding
                    // box in the facade frame) or the rectangle plus its L / U wings.
                    float fx0 = 0.0f, fx1 = 0.0f, fz0 = 0.0f, fz1 = 0.0f;
                    b.local_footprint_bounds(fx0, fx1, fz0, fz1);
                    pkg->simplified_colliders.push_back({
                        b.id,
                        "box",
                        b.local_to_world({(fx0 + fx1) * 0.5f, total_h * 0.5f, (fz0 + fz1) * 0.5f}),
                        {(fx1 - fx0) * 0.5f, total_h * 0.5f, (fz1 - fz0) * 0.5f},
                        b.yaw_rad,
                    });

                    // Exterior shell placements -> L1_Meso (Packed Level Actor / Nanite Assembly)
                    auto& c_ext = get_cell(StreamingLayer::L1_Meso, b.center.x, b.center.z, l1_sz, 1200.0f, "DL_City_Exteriors");
                    // Interior placements & furniture -> L3_Interior (Per-building data layer!)
                    auto& c_int = get_cell(StreamingLayer::L3_Interior, b.center.x, b.center.z, 32.0f, 45.0f,
                                           "DL_Building_" + std::to_string(b.id) + "_Interior", b.id);
                    ++pkg->total_interior_cells;

                    for (const auto& pl : b.placements) {
                        if (pl.is_interior) {
                            c_int.instance_count += 1;
                            c_int.estimated_triangles += 24;
                            c_int.bounds.expand(pl.world_pos);
                        } else {
                            c_ext.instance_count += 1;
                            c_ext.estimated_triangles += 48;
                            c_ext.bounds.expand(pl.world_pos);
                        }
                        ++pkg->total_instances;
                    }
                    for (const auto& fp : b.floorplans) {
                        for (const auto& r : fp.rooms) {
                            c_int.instance_count += r.furniture.size();
                            c_int.estimated_triangles += r.furniture.size() * 64;
                            pkg->total_instances += r.furniture.size();
                        }
                    }
                    c_ext.unique_meshes = std::max<std::size_t>(c_ext.unique_meshes, 6);
                    c_int.unique_meshes = std::max<std::size_t>(c_int.unique_meshes, 8);
                    c_ext.estimated_vram_mb += 1.2f;
                    c_int.estimated_vram_mb += 0.8f;
                }

                // Street props -> L2_Near
                for (const auto& prop : in.city->street_props) {
                    if (!is_finite_xz(prop.world_pos)) continue;
                    auto& c2 = get_cell(StreamingLayer::L2_Near, prop.world_pos.x, prop.world_pos.z, l2_sz, 220.0f, "DL_City_StreetProps");
                    c2.instance_count += 1;
                    c2.estimated_triangles += 120;
                    c2.bounds.expand(prop.world_pos);
                    c2.unique_meshes = 3;
                    ++pkg->total_instances;
                }
            }

            // Foliage InstanceSet: Canopy trees -> L1_Meso, Shrubs/Ground/Rocks -> L2_Near
            if (in.instances && !in.instances->empty()) {
                const auto& inst = *in.instances;
                const std::size_t inst_count = std::min(inst.positions.size(), inst.prototype_ids.size());
                for (std::size_t i = 0; i < inst_count; ++i) {
                    if (!is_finite_xz(inst.positions[i])) continue;
                    const InstanceFamily family = classify_instance(inst, inst.prototype_ids[i]);
                    if (family == InstanceFamily::ModularKit) {
                        // Architectural kit modules stream with the building exteriors, not with the foliage.
                        auto& cell = get_cell(StreamingLayer::L1_Meso, inst.positions[i].x, inst.positions[i].z, l1_sz, 1200.0f, "DL_City_ModularKit");
                        cell.instance_count += 1;
                        cell.estimated_triangles += 48;
                        cell.bounds.expand(inst.positions[i]);
                        cell.unique_meshes = std::max<std::size_t>(cell.unique_meshes, 6);
                        ++pkg->total_instances;
                        continue;
                    }
                    const bool is_canopy = (family == InstanceFamily::Canopy);
                    auto& cell = is_canopy
                                     ? get_cell(StreamingLayer::L1_Meso, inst.positions[i].x, inst.positions[i].z, l1_sz, 1000.0f, "DL_Foliage_Canopy")
                                     : get_cell(StreamingLayer::L2_Near, inst.positions[i].x, inst.positions[i].z, l2_sz, 180.0f, "DL_Foliage_Near");
                    cell.instance_count += 1;
                    cell.estimated_triangles += is_canopy ? 800 : 120;
                    cell.bounds.expand(inst.positions[i]);
                    cell.unique_meshes = std::max<std::size_t>(cell.unique_meshes, is_canopy ? 2 : 3);
                    ++pkg->total_instances;
                }
            }

            // Micro-details (cm): either baked into aggressive-cull L4 cells OR represented as lightweight runtime mask!
            if (in.micro_details && !in.micro_details->empty()) {
                if (micro_strat == "cells") {
                    const auto& md = *in.micro_details;
                    for (std::size_t i = 0; i < md.count(); ++i) {
                        if (!is_finite_xz(md.positions[i])) continue;
                        auto& c4 = get_cell(StreamingLayer::L4_MicroCm, md.positions[i].x, md.positions[i].z, l4_sz, 28.0f, "DL_Micro_Details_CM");
                        c4.instance_count += 1;
                        c4.estimated_triangles += 8;
                        c4.bounds.expand(md.positions[i]);
                        c4.unique_meshes = 5;
                        ++pkg->total_instances;
                    }
                } else {
                    // Runtime mask mode: 1 lightweight cell entry referencing micro_leaf_density.exr -> 0 saved leaf transforms!
                    auto& c4 = get_cell(StreamingLayer::L4_MicroCm, 0.0f, 0.0f, 512.0f, 28.0f, "DL_Micro_RuntimeMask");
                    c4.instance_count = 1;
                    c4.estimated_vram_mb = 2.0f;
                }
            }

            for (auto& [_, cell] : cell_map) {
                cell.estimated_vram_mb += static_cast<float>(cell.instance_count) * 0.00025f;
                if (cell.estimated_vram_mb > pkg->max_cell_vram_mb) {
                    pkg->max_cell_vram_mb = cell.estimated_vram_mb;
                }
                if (check_budget && (cell.instance_count > max_inst || cell.estimated_vram_mb > max_vram)) {
                    cell.over_budget = true;
                    ++pkg->over_budget_cells;
                }
                pkg->cells.push_back(std::move(cell));
            }

            res.output = in;
            res.output.game_package = std::move(pkg);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. game.export_ue5_package (Self-contained MIT-readable World Partition package for UE 5.5+ SeedxelUE)
    registry.register_op({
        "game.export_ue5_package",
        "GameExport",
        "Exports a complete World Partition-ready package (EXR Landscape/Weights, Exterior/Interior Buildings, HISM cells, ZoneGraph Nav, Simplified Colliders) consumable by the MIT SeedxelUE plugin (UE 5.5+).",
        1,
        1,
        {
            {"output_dir", "Package Directory", "Destination directory for the UE 5.5+ SeedxelWorldPackage", std::string("ue5_world_package")},
            {"export_baked_glbs", "Export Baked GLBs", "Also export baked city.glb / roads.glb / ruins.glb meshes", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty()) {
                res.error = "game.export_ue5_package requires world data on input 0";
                return res;
            }
            const auto& in = inputs[0];
            // output_dir is the user's chosen destination (any relative or absolute directory); every file name
            // used inside it is fixed or sanitised, so nothing is written outside of it.
            const std::string out_dir = param_str(node, "output_dir", "ue5_world_package");
            if (out_dir.empty()) {
                res.error = "game.export_ue5_package: output_dir must not be empty";
                return res;
            }
            const std::filesystem::path root = std::filesystem::path(out_dir).lexically_normal();
            const bool export_glbs = param_bool(node, "export_baked_glbs", true);

            std::error_code ec;
            std::filesystem::create_directories(root / "landscape", ec);
            std::filesystem::create_directories(root / "buildings", ec);
            std::filesystem::create_directories(root / "foliage", ec);
            std::filesystem::create_directories(root / "navigation", ec);
            std::filesystem::create_directories(root / "meshes", ec);

            nlohmann::json manifest{
                {"schema", "seedxel.ue5_package.v1"},
                {"target_unreal", "5.5+"},
                {"coordinate_system", "RightHanded_YUp_Meters_ConvertTo_UE_LeftHanded_ZUp_cm"},
                // Every yaw_rad of the package (buildings, placements, furniture, colliders, instances)
                {"yaw_convention", "local +X -> world (cos, 0, sin); local +Z (front) -> world (-sin, 0, cos)"},
            };

            // 1. Landscape & Weightmaps (32-bit float OpenEXR)
            if (in.heightfield && !in.heightfield->empty()) {
                const auto& hf = *in.heightfield;
                nlohmann::json jland{
                    {"width", hf.width},
                    {"height", hf.height},
                    {"world_size_x_m", hf.world_size_x},
                    {"world_size_z_m", hf.world_size_z},
                    {"layers", nlohmann::json::object()},
                };
                for (const auto& lname : hf.layer_names()) {
                    auto col = resolve_heightfield_cpu(hf, lname, ctx, &res.pcie_download_bytes);
                    if (!col) continue;
                    const auto exr_rel = "landscape/" + safe_file_stem(lname) + ".exr";
                    if (!io::write_exr_f32((root / exr_rel).string(), hf.width, hf.height, col->data(), &res.error)) {
                        return res;
                    }
                    jland["layers"][lname] = exr_rel;
                }
                manifest["landscape"] = std::move(jland);
            }

            // 2. Buildings separated into Exterior (L1 PLA) vs Interior (L3 Portal Data Layers) + Simplified Colliders
            if (in.city && !in.city->empty()) {
                nlohmann::json jext = nlohmann::json::array();
                nlohmann::json jint = nlohmann::json::array();
                for (const auto& b : in.city->buildings) {
                    nlohmann::json jb_ext{
                        {"building_id", b.id},
                        {"zone", static_cast<int>(b.zone)},
                        {"center_m", {b.center.x, b.center.y, b.center.z}},
                        {"yaw_rad", b.yaw_rad},
                        {"width_m", b.width_m},
                        {"depth_m", b.depth_m},
                        {"floors", b.floors},
                        {"floor_height_m", b.floor_height_m},
                        {"data_layer", "DL_City_Exteriors"},
                        {"shape", static_cast<int>(b.shape)},
                        {"roof_style", static_cast<int>(b.roof_style)},
                        {"civic_kind", static_cast<int>(b.civic_kind)},
                        {"is_landmark", b.is_landmark},
                        {"entrance_m", {b.entrance_world_pos.x, b.entrance_world_pos.y, b.entrance_world_pos.z}},
                        {"placements", nlohmann::json::array()},
                    };
                    // Exact outline of wall-to-wall (polygonal) buildings; width_m / depth_m then only describe
                    // the rectangular interior proxy. Empty for rectangular footprints.
                    nlohmann::json jpoly = nlohmann::json::array();
                    if (b.shape == BuildingFootprintShape::Polygonal) {
                        for (const auto& pv : b.footprint_polygon) {
                            jpoly.push_back({pv.x, pv.y, pv.z});
                        }
                    }
                    jb_ext["footprint_polygon_m"] = std::move(jpoly);
                    nlohmann::json jb_int{
                        {"building_id", b.id},
                        {"data_layer", "DL_Building_" + std::to_string(b.id) + "_Interior"},
                        {"cull_distance_m", 45.0},
                        {"placements", nlohmann::json::array()},
                        {"furniture", nlohmann::json::array()},
                    };
                    for (const auto& pl : b.placements) {
                        nlohmann::json jpl{
                            {"piece_id", pl.piece_id},
                            {"pos_m", {pl.world_pos.x, pl.world_pos.y, pl.world_pos.z}},
                            {"yaw_rad", pl.yaw_rad},
                            {"scale", {pl.scale.x, pl.scale.y, pl.scale.z}},
                            {"floor", pl.floor_index},
                        };
                        if (pl.is_interior) jb_int["placements"].push_back(std::move(jpl));
                        else jb_ext["placements"].push_back(std::move(jpl));
                    }
                    for (const auto& fp : b.floorplans) {
                        const float fy = static_cast<float>(fp.floor_index) * b.floor_height_m;
                        for (const auto& room : fp.rooms) {
                            for (const auto& furn : room.furniture) {
                                const Vec3f wp = b.local_to_world({furn.local_pos.x, fy + furn.local_pos.y, furn.local_pos.z});
                                jb_int["furniture"].push_back({
                                    {"kind", furn.kind},
                                    {"pos_m", {wp.x, wp.y, wp.z}},
                                    {"yaw_rad", b.yaw_rad + furn.local_yaw},
                                    {"size_m", {furn.size.x, furn.size.y, furn.size.z}},
                                });
                            }
                        }
                    }
                    jext.push_back(std::move(jb_ext));
                    jint.push_back(std::move(jb_int));
                }
                std::ofstream(root / "buildings/buildings_exterior_L1.json") << jext.dump(2) << '\n';
                std::ofstream(root / "buildings/buildings_interior_L3.json") << jint.dump(2) << '\n';
                manifest["buildings"] = {
                    {"count", in.city->buildings.size()},
                    {"exterior_file", "buildings/buildings_exterior_L1.json"},
                    {"interior_file", "buildings/buildings_interior_L3.json"},
                };
            }

            // 3. Partitioned HISM Foliage Cells (L1 Canopy + L2 Near)
            if (in.instances && !in.instances->empty()) {
                const auto& inst = *in.instances;
                nlohmann::json foliage_protos = nlohmann::json::array();
                nlohmann::json kit_protos = nlohmann::json::array();
                for (const auto& p : inst.prototypes) {
                    const bool is_kit = (p.stratum >= 3u || p.category == "modular_piece");
                    nlohmann::json jp{{"id", p.id}, {"name", p.name}, {"category", p.category}, {"stratum", p.stratum}};
                    if (!p.asset_path.empty()) jp["asset_path"] = p.asset_path;
                    if (is_kit) kit_protos.push_back(std::move(jp));
                    else foliage_protos.push_back(std::move(jp));
                }

                // The HISM grids use the cell sizes chosen by game.segment_world when it ran upstream, so the
                // exported cells are the ones listed in the manifest's streaming section.
                float l1_csz = 128.0f;
                float l2_csz = 32.0f;
                if (in.game_package) {
                    bool found_l1 = false, found_l2 = false;
                    for (const auto& c : in.game_package->cells) {
                        if (!(c.cell_size_m > 0.0f)) continue;
                        if (!found_l1 && c.layer == StreamingLayer::L1_Meso) {
                            l1_csz = c.cell_size_m;
                            found_l1 = true;
                        } else if (!found_l2 && c.layer == StreamingLayer::L2_Near) {
                            l2_csz = c.cell_size_m;
                            found_l2 = true;
                        }
                        if (found_l1 && found_l2) break;
                    }
                }

                nlohmann::json l1_cells = nlohmann::json::object();
                nlohmann::json l2_cells = nlohmann::json::object();
                nlohmann::json kit_cells = nlohmann::json::object();
                std::size_t foliage_count = 0;
                std::size_t kit_count = 0;
                const std::size_t inst_count = std::min(inst.positions.size(), inst.prototype_ids.size());
                for (std::size_t i = 0; i < inst_count; ++i) {
                    if (!is_finite_xz(inst.positions[i])) continue;
                    const uint32_t pid = inst.prototype_ids[i];
                    const InstanceFamily family = classify_instance(inst, pid);
                    const float csz = (family == InstanceFamily::Near) ? l2_csz : l1_csz;
                    const int32_t cx = static_cast<int32_t>(std::floor(inst.positions[i].x / csz));
                    const int32_t cz = static_cast<int32_t>(std::floor(inst.positions[i].z / csz));
                    const std::string key = std::to_string(cx) + "_" + std::to_string(cz);
                    nlohmann::json item = {
                        inst.positions[i].x, inst.positions[i].y, inst.positions[i].z,
                        i < inst.yaw_radians.size() ? inst.yaw_radians[i] : 0.0f,
                        i < inst.scales.size() ? inst.scales[i] : 1.0f,
                        pid,
                        i < inst.health.size() ? inst.health[i] : 1.0f,
                    };
                    if (family == InstanceFamily::ModularKit) {
                        kit_cells[key].push_back(std::move(item));
                        ++kit_count;
                    } else {
                        if (family == InstanceFamily::Canopy) l1_cells[key].push_back(std::move(item));
                        else l2_cells[key].push_back(std::move(item));
                        ++foliage_count;
                    }
                }
                std::ofstream(root / "foliage/hism_L1_canopy.json")
                    << nlohmann::json{{"cell_size_m", l1_csz}, {"cull_distance_m", 1000.0}, {"prototypes", foliage_protos}, {"cells", std::move(l1_cells)}}.dump() << '\n';
                std::ofstream(root / "foliage/hism_L2_near.json")
                    << nlohmann::json{{"cell_size_m", l2_csz}, {"cull_distance_m", 180.0}, {"prototypes", foliage_protos}, {"cells", std::move(l2_cells)}}.dump() << '\n';
                manifest["foliage"] = {
                    {"total_instances", foliage_count},
                    {"hism_L1_file", "foliage/hism_L1_canopy.json"},
                    {"hism_L2_file", "foliage/hism_L2_near.json"},
                };
                if (kit_count > 0) {
                    // Architectural kit modules (city.assemble_modular_kit) are building parts, not foliage.
                    std::ofstream(root / "buildings/modular_kit_hism.json")
                        << nlohmann::json{{"cell_size_m", l1_csz}, {"cull_distance_m", 1200.0}, {"prototypes", kit_protos}, {"cells", std::move(kit_cells)}}.dump() << '\n';
                    manifest["modular_kit"] = {
                        {"total_instances", kit_count},
                        {"hism_file", "buildings/modular_kit_hism.json"},
                        {"data_layer", "DL_City_ModularKit"},
                    };
                }
            }

            // 4. ZoneGraph / Multi-Agent Navigation & Smart Objects
            if (in.navigation && !in.navigation->empty()) {
                nlohmann::json wps = nlohmann::json::array();
                for (const auto& w : in.navigation->waypoints) {
                    wps.push_back({
                        {"id", w.id},
                        {"pos_m", {w.position.x, w.position.y, w.position.z}},
                        {"agent_mask", w.agent_mask},
                        {"entrance", w.is_building_entrance},
                        {"interior", w.is_interior},
                        {"building_id", w.building_id},
                        {"room_id", w.room_id},
                    });
                }
                nlohmann::json lnks = nlohmann::json::array();
                for (const auto& l : in.navigation->links) {
                    lnks.push_back({
                        {"from", l.from_id}, {"to", l.to_id},
                        {"agent_mask", l.agent_mask},
                        {"speed_kmh", l.speed_limit_kmh},
                        {"width_m", l.lane_width_m},
                        {"crosswalk", l.is_crosswalk},
                        {"stair", l.is_stair},
                    });
                }
                nlohmann::json sos = nlohmann::json::array();
                for (const auto& so : in.navigation->smart_objects) {
                    sos.push_back({
                        {"id", so.id}, {"kind", so.kind},
                        {"pos_m", {so.position.x, so.position.y, so.position.z}},
                        {"fwd", {so.forward.x, so.forward.y, so.forward.z}},
                        {"building_id", so.building_id},
                    });
                }
                std::ofstream(root / "navigation/zonegraph_nav.json")
                    << nlohmann::json{{"waypoints", std::move(wps)}, {"links", std::move(lnks)}, {"smart_objects", std::move(sos)}}.dump() << '\n';
                manifest["navigation"] = {
                    {"file", "navigation/zonegraph_nav.json"},
                    {"waypoints", in.navigation->waypoints.size()},
                    {"links", in.navigation->links.size()},
                    {"smart_objects", in.navigation->smart_objects.size()},
                };
            }

            // 5. Streaming segmentation & simplified colliders summary (if game.segment_world ran upstream)
            if (in.game_package && !in.game_package->empty()) {
                nlohmann::json jcells = nlohmann::json::array();
                for (const auto& c : in.game_package->cells) {
                    jcells.push_back({
                        {"layer", layer_name_str(c.layer)},
                        {"cx", c.cell_x}, {"cz", c.cell_z}, {"building_id", c.building_id},
                        {"cell_size_m", c.cell_size_m}, {"cull_distance_m", c.cull_distance_m},
                        {"data_layer", c.data_layer},
                        {"instances", c.instance_count},
                        {"estimated_vram_mb", c.estimated_vram_mb},
                        {"over_budget", c.over_budget},
                    });
                }
                nlohmann::json jcols = nlohmann::json::array();
                for (const auto& col : in.game_package->simplified_colliders) {
                    jcols.push_back({
                        {"building_id", col.building_id}, {"kind", col.kind},
                        {"center_m", {col.center.x, col.center.y, col.center.z}},
                        {"half_extents_m", {col.half_extents.x, col.half_extents.y, col.half_extents.z}},
                        {"yaw_rad", col.yaw_rad},
                    });
                }
                manifest["streaming"] = {
                    {"micro_strategy", in.game_package->micro_strategy},
                    {"cell_count", in.game_package->cells.size()},
                    {"interior_cells", in.game_package->total_interior_cells},
                    {"over_budget_cells", in.game_package->over_budget_cells},
                    {"max_cell_vram_mb", in.game_package->max_cell_vram_mb},
                    {"simplified_colliders", std::move(jcols)},
                    {"cells", std::move(jcells)},
                };
            }

            // 6. Optional baked GLBs
            if (export_glbs && in.mesh && in.mesh->vertex_count() > 0) {
                const auto glb_rel = "meshes/world_mesh.glb";
                if (io::write_mesh_glb((root / glb_rel).string(), *in.mesh, &res.error)) {
                    manifest["baked_mesh_glb"] = glb_rel;
                }
            }

            const auto manifest_path = (root / "seedxel_world.sxworld.json").string();
            std::ofstream mout(manifest_path);
            if (!mout) {
                res.error = "Cannot write UE5 package manifest: " + manifest_path;
                return res;
            }
            mout << manifest.dump(2) << '\n';

            auto out_pkg = in.game_package ? std::make_shared<GameWorldPackage>(*in.game_package)
                                           : std::make_shared<GameWorldPackage>();
            out_pkg->export_dir = root.string();
            out_pkg->manifest_path = manifest_path;

            res.output = in;
            res.output.game_package = std::move(out_pkg);
            res.output.metadata["ue5_package_manifest"] = manifest_path;
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 3. unreal.export_pcg (Optional PCG Graph JSON + Optional Slang -> HLSL Transpilation for UE 5.5+ PCG GPU!)
    registry.register_op({
        "unreal.export_pcg",
        "GameExport",
        "Optional Unreal Engine 5.5+ PCG exporter: outputs a native UPCGGraph specification (.sxpcg.json) and optionally transpiles a Slang compute kernel to HLSL for PCG GPU Compute.",
        1,
        1,
        {
            {"output_dir", "PCG Output Dir", "Destination directory for .sxpcg.json & optional .hlsl", std::string("ue5_pcg_export")},
            {"graph_name", "PCG Graph Name", "Target UPCGGraph asset name", std::string("PCG_SeedxelMicroScatter")},
            {"transpile_slang_to_hlsl", "Transpile Slang -> HLSL", "Compile custom Slang density kernel to HLSL (cs_6_0)", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            const std::string out_dir = param_str(node, "output_dir", "ue5_pcg_export");
            if (out_dir.empty()) {
                res.error = "unreal.export_pcg: output_dir must not be empty";
                return res;
            }
            const std::filesystem::path root = std::filesystem::path(out_dir).lexically_normal();
            // graph_name becomes a file name inside output_dir: it must not be a path that can leave it.
            const std::string gname = param_str(node, "graph_name", "PCG_SeedxelMicroScatter");
            if (!is_plain_file_name(gname) || std::filesystem::path(gname).is_absolute()) {
                res.error = "unreal.export_pcg: graph_name must be a plain asset name (no path separators, ':' or '..')";
                return res;
            }
            std::error_code ec;
            std::filesystem::create_directories(root, ec);

            const bool do_hlsl = param_bool(node, "transpile_slang_to_hlsl", true);

            nlohmann::json pcg_graph{
                {"schema", "seedxel.ue5_pcg.v1"},
                {"target_unreal", "5.5+"},
                {"graph_name", gname},
                {"nodes", nlohmann::json::array({
                    {{"id", "n_input"}, {"ue_class", "UPCGGraphInputNode"}},
                    {{"id", "n_sampler"}, {"ue_class", "UPCGSurfaceSamplerSettings"}, {"params", {{"PointsPerSquaredMeter", 0.35}, {"Looseness", 0.85}}}},
                    {{"id", "n_density"}, {"ue_class", "UPCGDensityFilterSettings"}, {"params", {{"LowerBound", 0.25}, {"UpperBound", 1.0}}}},
                    {{"id", "n_transform"}, {"ue_class", "UPCGTransformPointsSettings"}, {"params", {{"RotationMaxYaw", 360.0}, {"ScaleMin", 0.75}, {"ScaleMax", 1.35}}}},
                    {{"id", "n_spawner"}, {"ue_class", "UPCGStaticMeshSpawnerSettings"}, {"params", {{"CullDistanceCm", 2800.0}}}},
                })},
                {"edges", nlohmann::json::array({
                    {{"from", "n_input"}, {"from_pin", "Landscape"}, {"to", "n_sampler"}, {"to_pin", "Surface"}},
                    {{"from", "n_sampler"}, {"from_pin", "Out"}, {"to", "n_density"}, {"to_pin", "In"}},
                    {{"from", "n_density"}, {"from_pin", "Out"}, {"to", "n_transform"}, {"to_pin", "In"}},
                    {{"from", "n_transform"}, {"from_pin", "Out"}, {"to", "n_spawner"}, {"to_pin", "In"}},
                })},
            };

            if (do_hlsl && ctx.slang) {
                const std::string sample_slang =
                    "struct PcgParams { uint count; float minSlope; float maxSlope; float leafBoost; };\n"
                    "[[vk::push_constant]] ConstantBuffer<PcgParams> gP;\n"
                    "StructuredBuffer<float> gSlopeIn;\n"
                    "RWStructuredBuffer<float> gDensityOut;\n"
                    "[shader(\"compute\")] [numthreads(64, 1, 1)]\n"
                    "void computeMain(uint3 tid : SV_DispatchThreadID) {\n"
                    "    if (tid.x >= gP.count) return;\n"
                    "    float s = gSlopeIn[tid.x];\n"
                    "    float ok = (s >= gP.minSlope && s <= gP.maxSlope) ? 1.0 : 0.0;\n"
                    "    gDensityOut[tid.x] = ok * gP.leafBoost;\n"
                    "}\n";
                const auto hlsl_res = ctx.slang->compile_source_to_hlsl(sample_slang, "computeMain", "cs_6_0");
                if (!hlsl_res.ok) {
                    res.error = "Slang->HLSL transpilation failed: " + hlsl_res.diagnostics;
                    return res;
                }
                const auto hlsl_path = (root / (gname + "_kernel.hlsl")).string();
                std::ofstream hout(hlsl_path);
                hout << hlsl_res.hlsl;
                pcg_graph["pcg_gpu_hlsl_file"] = (gname + "_kernel.hlsl");
            }

            const auto pcg_path = (root / (gname + ".sxpcg.json")).string();
            std::ofstream pout(pcg_path);
            if (!pout) {
                res.error = "Cannot write PCG spec: " + pcg_path;
                return res;
            }
            pout << pcg_graph.dump(2) << '\n';

            res.output = inputs.empty() ? GeometryContainer{} : inputs[0];
            res.output.metadata["ue5_pcg_file"] = pcg_path;
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 4. mesh.build_meshlets (Real Cyprisme meshlet clusterization for Nanite/modern GPU pipelines!)
    registry.register_op({
        "mesh.build_meshlets",
        "Game",
        "Cleans and splits any PolyMesh (or terrain heightfield) into tight GPU meshlets with bounding spheres & normal cones using Cyprisme.",
        1,
        1,
        {
            {"max_vertices", "Max Vertices / Meshlet", "Meshlet vertex cap (typically 64)", int64_t{64}},
            {"max_triangles", "Max Triangles / Meshlet", "Meshlet triangle cap (typically 64 or 124)", int64_t{64}},
            {"terrain_stride", "Terrain Stride", "Grid stride when converting heightfield to mesh", int64_t{4}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty()) {
                res.error = "mesh.build_meshlets requires an input PolyMesh or Heightfield";
                return res;
            }
            std::shared_ptr<const PolyMesh> mesh = inputs[0].mesh;
            if (!mesh && inputs[0].heightfield && !inputs[0].heightfield->empty()) {
                auto hcol = resolve_heightfield_cpu(*inputs[0].heightfield, "height", ctx, &res.pcie_download_bytes, &res.error);
                if (!hcol) return res;
                const uint32_t stride = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "terrain_stride", 4), 1, 16));
                mesh = io::heightfield_to_polymesh(*inputs[0].heightfield, *hcol, stride);
            }
            if (!mesh || mesh->vertex_count() == 0 || !mesh->indices || mesh->indices->empty()) {
                res.error = "mesh.build_meshlets found no triangles to clusterize";
                return res;
            }

            const uint32_t max_v = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "max_vertices", 64), 16, 128));
            const uint32_t max_t = static_cast<uint32_t>(std::clamp<int64_t>(param_i64(node, "max_triangles", 64), 16, 128));

            std::size_t meshlet_count = 0;
            double avg_tris = 0.0;
            bool used_cyprism = false;

#ifdef SEEDXEL_HAS_CYPRISM
            {
                cyprisme::RawMesh raw;
                const auto& pos = *mesh->positions;
                raw.positions.reserve(pos.size());
                for (const auto& p : pos) {
                    // Seedxel Y-up meters -> Cyprisme Z-up cm
                    raw.positions.push_back({p.x * 100.0f, p.z * 100.0f, p.y * 100.0f});
                }
                if (mesh->normals && mesh->normals->size() == pos.size()) {
                    raw.normals.reserve(pos.size());
                    for (const auto& n : *mesh->normals) raw.normals.push_back({n.x, n.z, n.y});
                }
                if (mesh->uvs && mesh->uvs->size() == pos.size()) {
                    raw.uv0.reserve(pos.size());
                    for (const auto& uv : *mesh->uvs) raw.uv0.push_back({uv.x, uv.y});
                }
                raw.indices = *mesh->indices;
                raw.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(raw.indices.size())});

                cyprisme::CleanSettings cset;
                cset.optimizeTriangleOrder = false;
                cset.workerThreadCount = 1;
                auto clean_res = cyprisme::cleanMesh(raw, cset);
                if (!clean_res) {
                    res.error = "Cyprisme cleanMesh failed: " + std::string(clean_res.status().message);
                    return res;
                }
                cyprisme::MeshletBuildSettings mset;
                mset.maxVertices = max_v;
                mset.maxTriangles = max_t;
                mset.workerThreadCount = 1;
                auto ml_res = cyprisme::buildMeshlets(clean_res.value(), mset);
                if (!ml_res) {
                    res.error = "Cyprisme buildMeshlets failed: " + std::string(ml_res.status().message);
                    return res;
                }
                const auto& set = ml_res.value();
                meshlet_count = set.clusters.size();
                std::size_t total_tris = 0;
                for (const auto& c : set.clusters) total_tris += c.meshletTriangles.size() / 3u;
                avg_tris = meshlet_count > 0 ? static_cast<double>(total_tris) / static_cast<double>(meshlet_count) : 0.0;
                used_cyprism = true;
            }
#else
            meshlet_count = (mesh->triangle_count() + max_t - 1u) / max_t;
            avg_tris = meshlet_count > 0 ? static_cast<double>(mesh->triangle_count()) / static_cast<double>(meshlet_count) : 0.0;
#endif

            res.output = inputs[0];
            res.output.mesh = std::move(mesh);
            res.output.metadata["used_cyprism"] = used_cyprism ? "true" : "false";
            res.output.metadata["meshlet_count"] = std::to_string(meshlet_count);
            res.output.metadata["meshlet_avg_tris"] = std::to_string(avg_tris);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
