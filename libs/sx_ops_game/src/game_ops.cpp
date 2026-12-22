#include "sx/ops/game_ops.hpp"
#include "json_file.hpp"
#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"
#include "sx/io/exchange.hpp"

#include <nlohmann/json.hpp>

#ifdef SEEDXEL_HAS_CYPRISM
#include <cyprisme/cook/MeshCleaner.h>
#include <cyprisme/cook/MeshletBuilder.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <map>
#include <string>
#include <tuple>
#include <utility>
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

// Instance families by prototype stratum: 0 = canopy trees, 1-2 = shrubs / ground cover / rocks, 3 (or category
// "modular_piece") = architectural kit modules, 4 = street furniture (traffic lights, road signs).
enum class InstanceFamily { Canopy, Near, ModularKit, StreetFurniture };

InstanceFamily family_of(const InstancePrototype& proto) {
    if (proto.stratum == 3u || proto.category == "modular_piece") return InstanceFamily::ModularKit;
    if (proto.stratum == 4u) return InstanceFamily::StreetFurniture;
    return proto.stratum == 0u ? InstanceFamily::Canopy : InstanceFamily::Near;
}

InstanceFamily classify_instance(const InstanceSet& inst, uint32_t pid) {
    const InstancePrototype* proto = find_instance_prototype(inst, pid);
    return proto ? family_of(*proto) : InstanceFamily::Near;
}

// How each family streams: layer, distance at which it disappears, data layer, and triangles per instance when the
// prototype has no geometry of its own.
struct FamilyStreaming {
    StreamingLayer layer;
    float cull_distance_m;
    const char* data_layer;
    std::size_t triangles;
    std::size_t unique_meshes;
};

const FamilyStreaming& streaming_of(InstanceFamily family) {
    static const FamilyStreaming kCanopy{StreamingLayer::L1_Meso, 1000.0f, "DL_Foliage_Canopy", 800, 2};
    static const FamilyStreaming kNear{StreamingLayer::L2_Near, 180.0f, "DL_Foliage_Near", 120, 3};
    static const FamilyStreaming kKit{StreamingLayer::L1_Meso, 1200.0f, "DL_City_ModularKit", 48, 6};
    static const FamilyStreaming kFurniture{StreamingLayer::L2_Near, 220.0f, "DL_City_StreetFurniture", 200, 2};
    switch (family) {
        case InstanceFamily::Canopy: return kCanopy;
        case InstanceFamily::ModularKit: return kKit;
        case InstanceFamily::StreetFurniture: return kFurniture;
        case InstanceFamily::Near: break;
    }
    return kNear;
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

// Everything a cell holds loads and unloads together, so the data layer is part of its identity.
struct CellKey {
    StreamingLayer layer;
    int32_t cx;
    int32_t cz;
    uint32_t bldg_id;
    std::string data_layer;
    bool operator<(const CellKey& o) const {
        return std::tie(layer, cx, cz, bldg_id, data_layer) < std::tie(o.layer, o.cx, o.cz, o.bldg_id, o.data_layer);
    }
};

std::string file_error(const char* op, const std::string& what) { return std::string(op) + ": " + what; }

bool make_directory(const std::filesystem::path& dir, const char* op, std::string& error) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (std::filesystem::is_directory(dir, ec)) return true;
    error = file_error(op, "cannot create the directory '" + path_to_utf8(dir) + "'");
    return false;
}

void put_placement(std::string& out, const ModularPlacement& pl) {
    out += "{\"piece_id\":";
    put_json(out, pl.piece_id);
    out += ",\"pos_m\":";
    put_json(out, pl.world_pos);
    out += ",\"yaw_rad\":";
    put_json(out, pl.yaw_rad);
    out += ",\"scale\":";
    put_json(out, pl.scale);
    out += ",\"floor\":" + std::to_string(pl.floor_index) + "}";
}

void put_placements(std::string& out, const BuildingSpec& b, bool interior) {
    out += ",\"placements\":[";
    bool first = true;
    for (const auto& pl : b.placements) {
        if (pl.is_interior != interior) continue;
        out += first ? "\n" : ",\n";
        first = false;
        put_placement(out, pl);
    }
    out += "]";
}

void put_building_exterior(std::string& out, const BuildingSpec& b) {
    out += "{\"building_id\":" + std::to_string(b.id);
    out += ",\"zone\":" + std::to_string(static_cast<int>(b.zone));
    out += ",\"center_m\":";
    put_json(out, b.center);
    out += ",\"yaw_rad\":";
    put_json(out, b.yaw_rad);
    out += ",\"width_m\":";
    put_json(out, b.width_m);
    out += ",\"depth_m\":";
    put_json(out, b.depth_m);
    out += ",\"floors\":" + std::to_string(b.floors);
    out += ",\"floor_height_m\":";
    put_json(out, b.floor_height_m);
    out += ",\"data_layer\":\"DL_City_Exteriors\"";
    out += ",\"shape\":" + std::to_string(static_cast<int>(b.shape));
    out += ",\"roof_style\":" + std::to_string(static_cast<int>(b.roof_style));
    out += ",\"civic_kind\":" + std::to_string(static_cast<int>(b.civic_kind));
    out += b.is_landmark ? ",\"is_landmark\":true" : ",\"is_landmark\":false";
    out += ",\"entrance_m\":";
    put_json(out, b.entrance_world_pos);
    // Exact outline of wall-to-wall (polygonal) buildings; width_m / depth_m then only describe the rectangular
    // interior proxy. Empty for rectangular footprints.
    out += ",\"footprint_polygon_m\":[";
    if (b.shape == BuildingFootprintShape::Polygonal) {
        for (std::size_t i = 0; i < b.footprint_polygon.size(); ++i) {
            if (i > 0) out += ',';
            put_json(out, b.footprint_polygon[i]);
        }
    }
    out += "]";
    put_placements(out, b, false);
    out += "}";
}

void put_building_interior(std::string& out, const BuildingSpec& b) {
    out += "{\"building_id\":" + std::to_string(b.id);
    out += ",\"data_layer\":\"DL_Building_" + std::to_string(b.id) + "_Interior\",\"cull_distance_m\":45.0";
    put_placements(out, b, true);
    out += ",\"furniture\":[";
    bool first = true;
    for (const auto& fp : b.floorplans) {
        const float fy = fp.elevation_y - b.center.y; // Basement levels come after the attic in floor_index
        for (const auto& room : fp.rooms) {
            for (const auto& furn : room.furniture) {
                out += first ? "\n{\"kind\":" : ",\n{\"kind\":";
                first = false;
                put_json(out, furn.kind);
                out += ",\"pos_m\":";
                put_json(out, b.local_to_world({furn.local_pos.x, fy + furn.local_pos.y, furn.local_pos.z}));
                out += ",\"yaw_rad\":";
                put_json(out, b.yaw_rad + furn.local_yaw);
                out += ",\"size_m\":";
                put_json(out, furn.size);
                out += "}";
            }
        }
    }
    out += "]}";
}

// Instances of some families, grouped by square grid cell.
struct InstanceGrid {
    struct Cell {
        int32_t cx = 0, cz = 0;
        std::size_t first = 0, last = 0; // Range in `order`
    };
    std::vector<uint32_t> order; // Instance indices, cell by cell, in their original order inside a cell
    std::vector<Cell> cells;
};

InstanceGrid build_grid(const InstanceSet& inst, InstanceFamily family, float cell_size) {
    struct Entry {
        int32_t cx, cz;
        uint32_t index;
    };
    std::vector<Entry> entries;
    const std::size_t n = std::min(inst.positions.size(), inst.prototype_ids.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (!is_finite_xz(inst.positions[i]) || classify_instance(inst, inst.prototype_ids[i]) != family) continue;
        entries.push_back({static_cast<int32_t>(std::floor(inst.positions[i].x / cell_size)),
                           static_cast<int32_t>(std::floor(inst.positions[i].z / cell_size)), static_cast<uint32_t>(i)});
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return std::tie(a.cx, a.cz, a.index) < std::tie(b.cx, b.cz, b.index);
    });
    InstanceGrid grid;
    grid.order.reserve(entries.size());
    for (const Entry& e : entries) {
        if (grid.cells.empty() || grid.cells.back().cx != e.cx || grid.cells.back().cz != e.cz) {
            grid.cells.push_back({e.cx, e.cz, grid.order.size(), grid.order.size()});
        }
        grid.order.push_back(e.index);
        grid.cells.back().last = grid.order.size();
    }
    return grid;
}

// Writes one HISM file: instances are arrays whose first seven values never change place; the optional columns of
// the instance set follow them, and "instance_columns" names them all.
bool write_hism_file(const std::filesystem::path& path, const InstanceSet& inst, const InstanceGrid& grid, float cell_size,
                     float cull_distance, const nlohmann::json& prototypes, std::string& error) {
    const std::size_t n = inst.positions.size();
    const bool has_scale3 = inst.scales3.size() == n;
    const bool has_tilt = inst.tilts_rad.size() == n;
    const bool has_age = inst.ages_years.size() == n;
    nlohmann::json columns{"x_m", "y_m", "z_m", "yaw_rad", "scale", "prototype_id", "health"};
    if (has_scale3) for (const char* c : {"scale_x", "scale_y", "scale_z"}) columns.push_back(c); // Multiplied with "scale"
    if (has_tilt) for (const char* c : {"tilt_x_rad", "tilt_z_rad"}) columns.push_back(c); // Applied before the yaw
    if (has_age) columns.push_back("age_years");

    JsonFile file(path);
    std::string head = "{\"cell_size_m\":";
    put_json(head, cell_size);
    head += ",\"cull_distance_m\":";
    put_json(head, cull_distance);
    head += ",\"instance_columns\":" + columns.dump();
    head += ",\"prototypes\":" + prototypes.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + ",\"cells\":{\n";
    file.text(head);
    file.items(grid.cells.size(), 4, [&](std::string& out, std::size_t c) {
        const InstanceGrid::Cell& cell = grid.cells[c];
        out += "\"" + std::to_string(cell.cx) + "_" + std::to_string(cell.cz) + "\":[";
        for (std::size_t k = cell.first; k < cell.last; ++k) {
            const std::size_t i = grid.order[k];
            out += k > cell.first ? ",[" : "[";
            const auto value = [&](float v) {
                put_json(out, v);
                out += ',';
            };
            value(inst.positions[i].x);
            value(inst.positions[i].y);
            value(inst.positions[i].z);
            value(i < inst.yaw_radians.size() ? inst.yaw_radians[i] : 0.0f);
            value(i < inst.scales.size() ? inst.scales[i] : 1.0f);
            out += std::to_string(inst.prototype_ids[i]) + ",";
            value(i < inst.health.size() ? inst.health[i] : 1.0f);
            if (has_scale3) {
                value(inst.scales3[i].x);
                value(inst.scales3[i].y);
                value(inst.scales3[i].z);
            }
            if (has_tilt) {
                value(inst.tilts_rad[i].x);
                value(inst.tilts_rad[i].z);
            }
            if (has_age) value(inst.ages_years[i]);
            out.back() = ']';
        }
        out += "]";
    });
    file.text("}}\n");
    return file.close(error);
}

float percentile(std::vector<float> values, double fraction) {
    if (values.empty()) return 0.0f;
    const auto nth = values.begin() + static_cast<std::ptrdiff_t>(fraction * static_cast<double>(values.size() - 1u));
    std::nth_element(values.begin(), nth, values.end());
    return *nth;
}

// What unreal.export_pcg measures on one population of scattered objects.
struct ScatterPopulation {
    std::string name;
    std::size_t count = 0;
    double points_per_m2 = 0.35;
    float scale_min = 0.75f, scale_max = 1.35f; // 5th and 95th percentiles
    float slope_min = 0.0f, slope_max = 1.0f;   // Same, 0 = flat, 1 = vertical (unit of the "slope" layer)
    float cull_distance_m = 28.0f;
    nlohmann::json meshes = nlohmann::json::array(); // {name, weight[, asset_path][, size_cm]}
};

void measure_population(ScatterPopulation& pop, const std::vector<float>& scales, const std::vector<Vec3f>& normals, double area_m2) {
    pop.points_per_m2 = static_cast<double>(pop.count) / std::max(1.0, area_m2);
    if (!scales.empty()) {
        pop.scale_min = percentile(scales, 0.05);
        pop.scale_max = percentile(scales, 0.95);
    }
    if (!normals.empty()) {
        std::vector<float> slopes;
        slopes.reserve(normals.size());
        for (const Vec3f& n : normals) slopes.push_back(std::acos(std::clamp(n.y, 0.0f, 1.0f)) / 1.5707963f);
        pop.slope_min = percentile(slopes, 0.05);
        pop.slope_max = percentile(slopes, 0.95);
    }
}

const char* micro_kind_name(MicroDetailKind kind) {
    switch (kind) {
        case MicroDetailKind::FallenLeaf: return "FallenLeaf";
        case MicroDetailKind::Puddle: return "Puddle";
        case MicroDetailKind::Pebble: return "Pebble";
        case MicroDetailKind::Twig: return "Twig";
        case MicroDetailKind::UrbanTrash: return "UrbanTrash";
        case MicroDetailKind::CurbWeed: return "CurbWeed";
        case MicroDetailKind::WallMoss: return "WallMoss";
    }
    return "MicroDetail";
}

std::vector<ScatterPopulation> measure_scatter(const GeometryContainer& in) {
    Bounds3f bounds;
    double area = 0.0;
    if (in.heightfield && !in.heightfield->empty()) {
        area = static_cast<double>(in.heightfield->world_size_x) * in.heightfield->world_size_z;
    } else {
        if (in.micro_details) for (const Vec3f& p : in.micro_details->positions) if (is_finite_xz(p)) bounds.expand(p);
        if (in.instances) for (const Vec3f& p : in.instances->positions) if (is_finite_xz(p)) bounds.expand(p);
        area = static_cast<double>(bounds.max_pt.x - bounds.min_pt.x) * static_cast<double>(bounds.max_pt.z - bounds.min_pt.z);
    }

    std::vector<ScatterPopulation> out;
    if (in.micro_details && !in.micro_details->empty()) {
        const MicroDetailSet& md = *in.micro_details;
        ScatterPopulation pop;
        pop.name = "micro";
        pop.count = md.count();
        const float typical_cm = std::max(0.1f, percentile(md.scales_cm, 0.5));
        std::vector<float> scales;
        scales.reserve(md.scales_cm.size());
        for (const float s : md.scales_cm) scales.push_back(s / typical_cm);
        std::map<int, std::size_t> kinds;
        for (const MicroDetailKind k : md.kinds) ++kinds[static_cast<int>(k)];
        for (const auto& [kind, count] : kinds) {
            pop.meshes.push_back({{"name", micro_kind_name(static_cast<MicroDetailKind>(kind))}, {"weight", count}, {"size_cm", typical_cm}});
        }
        measure_population(pop, scales, md.normals, area);
        out.push_back(std::move(pop));
    }
    if (in.instances && !in.instances->empty()) {
        const InstanceSet& inst = *in.instances;
        const std::size_t n = std::min(inst.positions.size(), inst.prototype_ids.size());
        // Kit pieces and street furniture stand where a rule put them: a random scatter cannot reproduce that.
        for (const auto& [family, name] : {std::pair{InstanceFamily::Canopy, "canopy"}, std::pair{InstanceFamily::Near, "near"}}) {
            ScatterPopulation pop;
            pop.name = name;
            pop.cull_distance_m = streaming_of(family).cull_distance_m;
            std::vector<float> scales;
            std::vector<Vec3f> normals;
            std::map<uint32_t, std::size_t> used;
            for (std::size_t i = 0; i < n; ++i) {
                if (classify_instance(inst, inst.prototype_ids[i]) != family) continue;
                ++pop.count;
                ++used[inst.prototype_ids[i]];
                if (i < inst.scales.size()) scales.push_back(inst.scales[i]);
                if (i < inst.normals.size()) normals.push_back(inst.normals[i]);
            }
            if (pop.count == 0) continue;
            for (const auto& [pid, count] : used) {
                const InstancePrototype* proto = find_instance_prototype(inst, pid);
                nlohmann::json mesh{{"name", proto ? proto->name : "prototype_" + std::to_string(pid)}, {"weight", count}};
                if (proto && !proto->asset_path.empty()) mesh["asset_path"] = proto->asset_path;
                pop.meshes.push_back(std::move(mesh));
            }
            measure_population(pop, scales, normals, area);
            out.push_back(std::move(pop));
        }
    }
    return out;
}

struct Meshlet {
    uint32_t first_index = 0;
    uint32_t index_count = 0;
    uint32_t vertex_count = 0;
    Vec3f center{0.0f, 0.0f, 0.0f};
    float radius = 0.0f;
    Vec3f cone_axis{0.0f, 1.0f, 0.0f};
    float cone_cutoff = 1.0f; // Back-facing when dot(center - eye, axis) >= cutoff * |center - eye| + radius
};

struct MeshletMesh {
    std::shared_ptr<PolyMesh> mesh; // Triangles of a meshlet are consecutive in the index buffer
    std::vector<Meshlet> meshlets;
};

#ifdef SEEDXEL_HAS_CYPRISM
// Seedxel (Y up, metres) <-> Cyprisme (Z up, centimetres): a rotation, so the winding and the cones stay valid.
cyskalyr::Vec3 to_z_up(const Vec3f& v, float scale) { return {v.x * scale, -v.z * scale, v.y * scale}; }
Vec3f to_y_up(const cyskalyr::Vec3& v, float scale) { return {v.x * scale, v.z * scale, -v.y * scale}; }

bool build_meshlets(const PolyMesh& in, uint32_t max_v, uint32_t max_t, MeshletMesh& out, std::string& error) {
    cyprisme::RawMesh raw;
    const auto& pos = *in.positions;
    raw.positions.reserve(pos.size());
    for (const auto& p : pos) raw.positions.push_back(to_z_up(p, 100.0f));
    if (in.normals && in.normals->size() == pos.size()) {
        raw.normals.reserve(pos.size());
        for (const auto& n : *in.normals) raw.normals.push_back(to_z_up(n, 1.0f));
    }
    if (in.uvs && in.uvs->size() == pos.size()) {
        raw.uv0.reserve(pos.size());
        for (const auto& uv : *in.uvs) raw.uv0.push_back({uv.x, uv.y});
    }
    if (in.colors && in.colors->size() == pos.size()) {
        raw.colors.reserve(pos.size());
        for (const auto& c : *in.colors) raw.colors.push_back({c.x, c.y, c.z, 1.0f});
    }
    raw.indices = *in.indices;
    raw.submeshes.push_back({0u, 0u, static_cast<cyprisme::u32>(raw.indices.size())});

    cyprisme::CleanSettings cset;
    cset.optimizeTriangleOrder = false;
    cset.generateMissingTangents = false;
    const auto cleaned = cyprisme::cleanMesh(raw, cset);
    if (!cleaned) {
        error = "Cyprisme cleanMesh failed: " + std::string(cleaned.status().message);
        return false;
    }
    cyprisme::MeshletBuildSettings mset;
    mset.maxVertices = max_v;
    mset.maxTriangles = max_t;
    const auto built = cyprisme::buildMeshlets(cleaned.value(), mset);
    if (!built) {
        error = "Cyprisme buildMeshlets failed: " + std::string(built.status().message);
        return false;
    }

    const cyprisme::RawMesh& src = cleaned.value().mesh;
    const std::size_t nv = src.positions.size();
    auto positions = std::make_shared<std::vector<Vec3f>>(nv);
    for (std::size_t i = 0; i < nv; ++i) (*positions)[i] = to_y_up(src.positions[i], 0.01f);
    out.mesh = std::make_shared<PolyMesh>();
    out.mesh->positions = std::move(positions);
    if (src.normals.size() == nv) {
        auto normals = std::make_shared<std::vector<Vec3f>>(nv);
        for (std::size_t i = 0; i < nv; ++i) (*normals)[i] = to_y_up(src.normals[i], 1.0f);
        out.mesh->normals = std::move(normals);
    }
    if (src.uv0.size() == nv) {
        auto uvs = std::make_shared<std::vector<Vec2f>>(nv);
        for (std::size_t i = 0; i < nv; ++i) (*uvs)[i] = {src.uv0[i].x, src.uv0[i].y};
        out.mesh->uvs = std::move(uvs);
    }
    if (src.colors.size() == nv) {
        auto colors = std::make_shared<std::vector<Vec3f>>(nv);
        for (std::size_t i = 0; i < nv; ++i) (*colors)[i] = {src.colors[i].x, src.colors[i].y, src.colors[i].z};
        out.mesh->colors = std::move(colors);
    }
    auto indices = std::make_shared<std::vector<uint32_t>>();
    indices->reserve(src.indices.size());
    for (const cyprisme::BuiltCluster& c : built.value().clusters) {
        Meshlet m;
        m.first_index = static_cast<uint32_t>(indices->size());
        m.index_count = static_cast<uint32_t>(c.meshletTriangles.size());
        m.vertex_count = static_cast<uint32_t>(c.meshletVertices.size());
        m.center = to_y_up(c.boundingSphere.center, 0.01f);
        m.radius = c.boundingSphere.radius * 0.01f;
        m.cone_axis = to_y_up(c.normalCone.axis, 1.0f);
        m.cone_cutoff = c.normalCone.cutoff;
        for (const cyprisme::u8 local : c.meshletTriangles) indices->push_back(c.meshletVertices[local]);
        out.meshlets.push_back(m);
    }
    out.mesh->indices = std::move(indices);
    return true;
}
#else
// Fills each meshlet with the triangles in their input order until one of the two limits is reached.
bool build_meshlets(const PolyMesh& in, uint32_t max_v, uint32_t max_t, MeshletMesh& out, std::string& error) {
    const auto& pos = *in.positions;
    const auto& idx = *in.indices;
    for (const uint32_t i : idx) {
        if (i >= pos.size()) {
            error = "an index is out of range";
            return false;
        }
    }
    const std::size_t end = idx.size() / 3u * 3u;
    std::vector<uint32_t> owner(pos.size(), UINT32_MAX); // Last meshlet that used a vertex
    for (std::size_t t = 0; t < end; t += 3u) {
        const auto new_vertices = [&](uint32_t meshlet) {
            uint32_t n = 0;
            for (std::size_t k = 0; k < 3; ++k) n += owner[idx[t + k]] != meshlet ? 1u : 0u;
            return n;
        };
        uint32_t id = static_cast<uint32_t>(out.meshlets.size()) - 1u;
        if (out.meshlets.empty() || out.meshlets.back().index_count >= max_t * 3u ||
            out.meshlets.back().vertex_count + new_vertices(id) > max_v) {
            Meshlet m;
            m.first_index = static_cast<uint32_t>(t);
            out.meshlets.push_back(m);
            ++id;
        }
        Meshlet& m = out.meshlets.back();
        for (std::size_t k = 0; k < 3; ++k) {
            uint32_t& o = owner[idx[t + k]];
            if (o != id) ++m.vertex_count;
            o = id;
        }
        m.index_count += 3u;
    }
    for (Meshlet& m : out.meshlets) {
        Bounds3f box;
        for (uint32_t i = 0; i < m.index_count; ++i) box.expand(pos[idx[m.first_index + i]]);
        m.center = (box.min_pt + box.max_pt) * 0.5f;
        for (uint32_t i = 0; i < m.index_count; ++i) {
            const Vec3f d = pos[idx[m.first_index + i]] - m.center;
            m.radius = std::max(m.radius, std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z));
        }
    }
    out.mesh = std::make_shared<PolyMesh>(in);
    return true;
}
#endif

} // namespace

void register_game_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    // 1. game.segment_world (Optional size-coherent streaming segmentation L0->L4 + simplified colliders + optional budget check)
    registry.register_op({
        "game.segment_world",
        "GameExport",
        "Optionally segments world data by object scale into streaming layers (L0 Macro -> L1 Meso/Exteriors -> L2 Near -> L3 Portal Interiors -> L4 Micro cm), builds simplified colliders, and evaluates optional per-cell budgets. A cell only holds objects of one data layer. Destroyed buildings are left out.",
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
            if (micro_strat != "runtime_mask" && micro_strat != "cells") {
                res.error = "game.segment_world: unknown micro_strategy '" + micro_strat + "' (runtime_mask, cells)";
                return res;
            }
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
                CellKey key{layer, cx, cz, bldg_id, data_layer};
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
                float ground_min = 0.0f, ground_max = 200.0f; // Until a GPU-resident terrain is read back
                if (in.heightfield->layer("height")) {
                    const HeightfieldStats stats = in.heightfield->compute_stats("height");
                    ground_min = stats.min_value;
                    ground_max = stats.max_value;
                }
                c0.bounds.expand({0.0f, ground_min, 0.0f});
                c0.bounds.expand({in.heightfield->world_size_x, ground_max, in.heightfield->world_size_z});
            }

            // L1 Meso (Building Exteriors) + L3 Interior (Portal-Gated per Building) + Simplified Box Colliders!
            if (in.city && !in.city->empty()) {
                for (const auto& b : in.city->buildings) {
                    if (b.is_destroyed) continue;
                    ++pkg->total_buildings;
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

            // Instances: canopy trees and kit modules -> L1_Meso, shrubs / ground / rocks and street furniture -> L2_Near
            if (in.instances && !in.instances->empty()) {
                const auto& inst = *in.instances;
                const std::size_t inst_count = std::min(inst.positions.size(), inst.prototype_ids.size());
                for (std::size_t i = 0; i < inst_count; ++i) {
                    if (!is_finite_xz(inst.positions[i])) continue;
                    const InstancePrototype* proto = find_instance_prototype(inst, inst.prototype_ids[i]);
                    const FamilyStreaming& how = streaming_of(proto ? family_of(*proto) : InstanceFamily::Near);
                    const float cell_sz = how.layer == StreamingLayer::L1_Meso ? l1_sz : l2_sz;
                    auto& cell = get_cell(how.layer, inst.positions[i].x, inst.positions[i].z, cell_sz, how.cull_distance_m, how.data_layer);
                    cell.instance_count += 1;
                    cell.estimated_triangles += proto && proto->mesh ? proto->mesh->triangle_count() : how.triangles;
                    cell.bounds.expand(inst.positions[i]);
                    cell.unique_meshes = std::max(cell.unique_meshes, how.unique_meshes);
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
        "Exports a World Partition-ready package for the MIT SeedxelUE plugin (UE 5.5+): EXR landscape layers, exterior and interior buildings (destroyed ones are left out), HISM cells of the foliage, kit modules and street furniture, prototype meshes, navigation graph and simplified colliders. Fails when any file cannot be written.",
        1,
        1,
        {
            {"output_dir", "Package Directory", "Destination directory for the UE 5.5+ SeedxelWorldPackage", std::string("ue5_world_package")},
            {"export_baked_glbs", "Export Baked GLBs", "Also write the input mesh (meshes/world_mesh.glb) and the instance prototypes that have their own geometry", true},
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
            const std::filesystem::path root = path_from_utf8(out_dir).lexically_normal();
            const bool export_glbs = param_bool(node, "export_baked_glbs", true);

            constexpr const char* kOp = "game.export_ue5_package";
            for (const char* dir : {"landscape", "buildings", "foliage", "navigation", "meshes"}) {
                if (!make_directory(root / dir, kOp, res.error)) return res;
            }
            const auto wrote = [&](const std::string& relative) { res.written_files.push_back(path_to_utf8(root / relative)); };
            const auto close = [&](JsonFile& file, const std::string& relative) {
                std::string why;
                if (!file.close(why)) {
                    res.error = file_error(kOp, why);
                    return false;
                }
                wrote(relative);
                return true;
            };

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
                struct Layer {
                    std::string file;
                    FloatColumnPtr values;
                    std::string error;
                };
                std::vector<Layer> layers;
                for (const auto& lname : hf.layer_names()) {
                    auto col = resolve_heightfield_cpu(hf, lname, ctx, &res.pcie_download_bytes);
                    if (!col) continue;
                    std::string file = "landscape/" + safe_file_stem(lname) + ".exr";
                    // Two layers whose names only differ by replaced characters must not share a file.
                    for (int k = 2; std::any_of(layers.begin(), layers.end(), [&](const Layer& l) { return l.file == file; }); ++k) {
                        file = "landscape/" + safe_file_stem(lname) + "_" + std::to_string(k) + ".exr";
                    }
                    jland["layers"][lname] = file;
                    layers.push_back({std::move(file), std::move(col), {}});
                }
                parallel_for(0, layers.size(), 1, [&](std::size_t begin, std::size_t end) {
                    for (std::size_t i = begin; i < end; ++i) {
                        Layer& l = layers[i];
                        if (!io::write_exr_f32(path_to_utf8(root / l.file), hf.width, hf.height, l.values->data(), &l.error) && l.error.empty()) {
                            l.error = "write error";
                        }
                    }
                });
                for (const Layer& l : layers) {
                    if (!l.error.empty()) {
                        res.error = file_error(kOp, "cannot write '" + path_to_utf8(root / l.file) + "': " + l.error);
                        return res;
                    }
                    wrote(l.file);
                }
                manifest["landscape"] = std::move(jland);
            }

            // 2. Buildings separated into Exterior (L1 PLA) vs Interior (L3 Portal Data Layers) + Simplified Colliders
            if (in.city && !in.city->empty()) {
                std::vector<const BuildingSpec*> standing;
                nlohmann::json destroyed = nlohmann::json::array();
                for (const auto& b : in.city->buildings) {
                    if (b.is_destroyed) destroyed.push_back(b.id);
                    else standing.push_back(&b);
                }
                const std::string ext_rel = "buildings/buildings_exterior_L1.json", int_rel = "buildings/buildings_interior_L3.json";
                JsonFile exterior(root / ext_rel);
                exterior.text("[\n");
                exterior.items(standing.size(), 4, [&](std::string& out, std::size_t i) { put_building_exterior(out, *standing[i]); });
                exterior.text("]\n");
                if (!close(exterior, ext_rel)) return res;
                JsonFile interior(root / int_rel);
                interior.text("[\n");
                interior.items(standing.size(), 4, [&](std::string& out, std::size_t i) { put_building_interior(out, *standing[i]); });
                interior.text("]\n");
                if (!close(interior, int_rel)) return res;
                manifest["buildings"] = {
                    {"count", standing.size()},
                    {"destroyed_building_ids", std::move(destroyed)},
                    {"exterior_file", ext_rel},
                    {"interior_file", int_rel},
                };
            }

            // 3. Instances, one HISM file per family
            if (in.instances && !in.instances->empty()) {
                const auto& inst = *in.instances;
                nlohmann::json foliage_protos = nlohmann::json::array();
                nlohmann::json kit_protos = nlohmann::json::array();
                nlohmann::json furniture_protos = nlohmann::json::array();
                for (const auto& p : inst.prototypes) {
                    nlohmann::json jp{{"id", p.id}, {"name", p.name}, {"category", p.category}, {"stratum", p.stratum}};
                    if (!p.asset_path.empty()) jp["asset_path"] = p.asset_path;
                    if (export_glbs && p.mesh && p.mesh->triangle_count() > 0) {
                        const std::string rel = "meshes/" + safe_file_stem(p.name) + "_" + std::to_string(p.id) + ".glb";
                        std::string why;
                        if (!io::write_mesh_glb(path_to_utf8(root / rel), *p.mesh, &why)) {
                            res.error = file_error(kOp, "cannot write '" + path_to_utf8(root / rel) + "': " + why);
                            return res;
                        }
                        wrote(rel);
                        jp["mesh_glb"] = rel;
                    }
                    switch (family_of(p)) {
                        case InstanceFamily::ModularKit: kit_protos.push_back(std::move(jp)); break;
                        case InstanceFamily::StreetFurniture: furniture_protos.push_back(std::move(jp)); break;
                        default: foliage_protos.push_back(std::move(jp)); break;
                    }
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

                const auto write_family = [&](InstanceFamily family, const nlohmann::json& protos, const std::string& rel, std::size_t& count, bool even_empty) {
                    const FamilyStreaming& how = streaming_of(family);
                    const float csz = how.layer == StreamingLayer::L1_Meso ? l1_csz : l2_csz;
                    const InstanceGrid grid = build_grid(inst, family, csz);
                    count = grid.order.size();
                    if (count == 0 && !even_empty) return true;
                    std::string why;
                    if (!write_hism_file(root / rel, inst, grid, csz, how.cull_distance_m, protos, why)) {
                        res.error = file_error(kOp, why);
                        return false;
                    }
                    wrote(rel);
                    return true;
                };
                const std::string canopy_rel = "foliage/hism_L1_canopy.json", near_rel = "foliage/hism_L2_near.json";
                const std::string kit_rel = "buildings/modular_kit_hism.json", furniture_rel = "buildings/street_furniture_hism.json";
                std::size_t canopy_count = 0, near_count = 0, kit_count = 0, furniture_count = 0;
                if (!write_family(InstanceFamily::Canopy, foliage_protos, canopy_rel, canopy_count, true) ||
                    !write_family(InstanceFamily::Near, foliage_protos, near_rel, near_count, true) ||
                    !write_family(InstanceFamily::ModularKit, kit_protos, kit_rel, kit_count, false) ||
                    !write_family(InstanceFamily::StreetFurniture, furniture_protos, furniture_rel, furniture_count, false)) {
                    return res;
                }
                manifest["foliage"] = {
                    {"total_instances", canopy_count + near_count},
                    {"hism_L1_file", canopy_rel},
                    {"hism_L2_file", near_rel},
                };
                if (kit_count > 0) {
                    manifest["modular_kit"] = {{"total_instances", kit_count}, {"hism_file", kit_rel}, {"data_layer", "DL_City_ModularKit"}};
                }
                if (furniture_count > 0) {
                    manifest["street_furniture"] = {
                        {"total_instances", furniture_count}, {"hism_file", furniture_rel}, {"data_layer", "DL_City_StreetFurniture"}};
                }
            }

            // 4. ZoneGraph / Multi-Agent Navigation & Smart Objects
            if (in.navigation && !in.navigation->empty()) {
                const NavigationGraph& nav = *in.navigation;
                const std::string nav_rel = "navigation/zonegraph_nav.json";
                const auto flag = [](bool v) { return v ? "true" : "false"; };
                JsonFile file(root / nav_rel);
                file.text("{\"waypoints\":[\n");
                file.items(nav.waypoints.size(), 512, [&](std::string& out, std::size_t i) {
                    const auto& w = nav.waypoints[i];
                    out += "{\"id\":" + std::to_string(w.id) + ",\"pos_m\":";
                    put_json(out, w.position);
                    out += ",\"agent_mask\":" + std::to_string(w.agent_mask) + ",\"entrance\":" + flag(w.is_building_entrance) +
                           ",\"interior\":" + flag(w.is_interior) + ",\"building_id\":" + std::to_string(w.building_id) +
                           ",\"room_id\":" + std::to_string(w.room_id) + "}";
                });
                file.text("],\"links\":[\n");
                file.items(nav.links.size(), 512, [&](std::string& out, std::size_t i) {
                    const auto& l = nav.links[i];
                    out += "{\"from\":" + std::to_string(l.from_id) + ",\"to\":" + std::to_string(l.to_id) +
                           ",\"agent_mask\":" + std::to_string(l.agent_mask) + ",\"speed_kmh\":";
                    put_json(out, l.speed_limit_kmh);
                    out += ",\"width_m\":";
                    put_json(out, l.lane_width_m);
                    out += std::string(",\"crosswalk\":") + flag(l.is_crosswalk) + ",\"stair\":" + flag(l.is_stair) + "}";
                });
                file.text("],\"smart_objects\":[\n");
                file.items(nav.smart_objects.size(), 512, [&](std::string& out, std::size_t i) {
                    const auto& so = nav.smart_objects[i];
                    out += "{\"id\":" + std::to_string(so.id) + ",\"kind\":";
                    put_json(out, so.kind);
                    out += ",\"pos_m\":";
                    put_json(out, so.position);
                    out += ",\"fwd\":";
                    put_json(out, so.forward);
                    out += ",\"building_id\":" + std::to_string(so.building_id) + "}";
                });
                file.text("]}\n");
                if (!close(file, nav_rel)) return res;
                manifest["navigation"] = {
                    {"file", nav_rel},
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
                const std::string glb_rel = "meshes/world_mesh.glb";
                std::string why;
                if (!io::write_mesh_glb(path_to_utf8(root / glb_rel), *in.mesh, &why)) {
                    res.error = file_error(kOp, "cannot write '" + path_to_utf8(root / glb_rel) + "': " + why);
                    return res;
                }
                wrote(glb_rel);
                manifest["baked_mesh_glb"] = glb_rel;
            }

            // The manifest comes last: a package that has one is complete.
            const std::string manifest_rel = "seedxel_world.sxworld.json";
            const std::string manifest_path = path_to_utf8(root / manifest_rel);
            JsonFile manifest_file(root / manifest_rel);
            manifest_file.text(manifest.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) + "\n");
            if (!close(manifest_file, manifest_rel)) return res;

            auto out_pkg = in.game_package ? std::make_shared<GameWorldPackage>(*in.game_package)
                                           : std::make_shared<GameWorldPackage>();
            out_pkg->export_dir = path_to_utf8(root);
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
        "Describes, for the PCG framework of Unreal Engine 5.5+, a graph that scatters like the input does: density, scale and slope ranges, meshes and cull distance are measured on the micro details and on the foliage instances (canopy and near) it receives. Without either, a generic micro scatter is described. Writes a .sxpcg.json specification and optionally an HLSL slope filter transpiled from Slang.",
        1,
        1,
        {
            {"output_dir", "PCG Output Dir", "Destination directory for .sxpcg.json & optional .hlsl", std::string("ue5_pcg_export")},
            {"graph_name", "PCG Graph Name", "Target UPCGGraph asset name", std::string("PCG_SeedxelMicroScatter")},
            {"transpile_slang_to_hlsl", "Transpile Slang -> HLSL", "Also compile the slope filter kernel to HLSL (cs_6_0); its parameters are in the .sxpcg.json", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            const std::string out_dir = param_str(node, "output_dir", "ue5_pcg_export");
            if (out_dir.empty()) {
                res.error = "unreal.export_pcg: output_dir must not be empty";
                return res;
            }
            const std::filesystem::path root = path_from_utf8(out_dir).lexically_normal();
            // graph_name becomes a file name inside output_dir: it must not be a path that can leave it.
            const std::string gname = param_str(node, "graph_name", "PCG_SeedxelMicroScatter");
            if (!is_plain_file_name(gname)) {
                res.error = "unreal.export_pcg: graph_name must be a plain asset name (no path separators, ':' or '..')";
                return res;
            }
            constexpr const char* kOp = "unreal.export_pcg";
            if (!make_directory(root, kOp, res.error)) return res;
            const bool do_hlsl = param_bool(node, "transpile_slang_to_hlsl", true);

            std::vector<ScatterPopulation> populations;
            if (!inputs.empty()) populations = measure_scatter(inputs[0]);
            const bool measured = !populations.empty();
            if (!measured) {
                ScatterPopulation generic;
                generic.name = "generic";
                populations.push_back(std::move(generic));
            }

            nlohmann::json nodes = nlohmann::json::array({{{"id", "n_input"}, {"ue_class", "UPCGGraphInputNode"}}});
            nlohmann::json edges = nlohmann::json::array();
            for (std::size_t i = 0; i < populations.size(); ++i) {
                const ScatterPopulation& pop = populations[i];
                const std::string suffix = i == 0 ? "" : "_" + pop.name;
                const auto id = [&](const char* base) { return std::string(base) + suffix; };
                // Half the mean spacing: larger points would exclude each other and thin the scatter out.
                const double extent_cm = 50.0 / std::sqrt(std::max(1e-6, pop.points_per_m2));
                nodes.push_back({{"id", id("n_sampler")}, {"ue_class", "UPCGSurfaceSamplerSettings"}, {"population", pop.name},
                                 {"params", {{"PointsPerSquaredMeter", pop.points_per_m2}, {"PointExtents", {extent_cm, extent_cm, extent_cm}}, {"Looseness", 0.85}}}});
                nodes.push_back({{"id", id("n_density")}, {"ue_class", "UPCGDensityFilterSettings"}, {"params", {{"LowerBound", 0.25}, {"UpperBound", 1.0}}}});
                nodes.push_back({{"id", id("n_transform")}, {"ue_class", "UPCGTransformPointsSettings"},
                                 {"params", {{"RotationMaxYaw", 360.0}, {"ScaleMin", pop.scale_min}, {"ScaleMax", pop.scale_max}}}});
                nodes.push_back({{"id", id("n_spawner")}, {"ue_class", "UPCGStaticMeshSpawnerSettings"},
                                 {"params", {{"CullDistanceCm", pop.cull_distance_m * 100.0f}, {"MeshEntries", pop.meshes}}}});
                edges.push_back({{"from", "n_input"}, {"from_pin", "Landscape"}, {"to", id("n_sampler")}, {"to_pin", "Surface"}});
                edges.push_back({{"from", id("n_sampler")}, {"from_pin", "Out"}, {"to", id("n_density")}, {"to_pin", "In"}});
                edges.push_back({{"from", id("n_density")}, {"from_pin", "Out"}, {"to", id("n_transform")}, {"to_pin", "In"}});
                edges.push_back({{"from", id("n_transform")}, {"from_pin", "Out"}, {"to", id("n_spawner")}, {"to_pin", "In"}});
            }
            nlohmann::json pcg_graph{
                {"schema", "seedxel.ue5_pcg.v1"},
                {"target_unreal", "5.5+"},
                {"graph_name", gname},
                {"measured_from_input", measured},
                {"nodes", std::move(nodes)},
                {"edges", std::move(edges)},
            };

            if (do_hlsl && !ctx.slang) {
                res.error = "unreal.export_pcg: the Slang compiler is not available; set transpile_slang_to_hlsl to false to export the graph alone";
                return res;
            }
            if (do_hlsl) {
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
                const std::string hlsl_name = gname + "_kernel.hlsl";
                JsonFile hlsl(root / path_from_utf8(hlsl_name));
                hlsl.text(hlsl_res.hlsl);
                std::string why;
                if (!hlsl.close(why)) {
                    res.error = file_error(kOp, why);
                    return res;
                }
                res.written_files.push_back(path_to_utf8(root / path_from_utf8(hlsl_name)));
                pcg_graph["pcg_gpu_hlsl_file"] = hlsl_name;
                nlohmann::json kernel_params = nlohmann::json::object();
                for (const ScatterPopulation& pop : populations) {
                    kernel_params[pop.name] = {{"minSlope", pop.slope_min}, {"maxSlope", pop.slope_max}, {"leafBoost", 1.0}};
                }
                pcg_graph["pcg_gpu_params"] = {{"slope_unit", "0 = flat, 1 = vertical"}, {"populations", std::move(kernel_params)}};
            }

            const std::filesystem::path pcg_file = root / path_from_utf8(gname + ".sxpcg.json");
            const std::string pcg_path = path_to_utf8(pcg_file);
            JsonFile spec(pcg_file);
            spec.text(pcg_graph.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) + "\n");
            std::string why;
            if (!spec.close(why)) {
                res.error = file_error(kOp, why);
                return res;
            }
            res.written_files.push_back(pcg_path);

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
        "Cleans a PolyMesh (or a terrain heightfield) and reorders its triangles meshlet by meshlet, each within the vertex and triangle limits. Cyprisme builds compact meshlets with normal cones; without it they follow the input order. An optional file lists the index range, bounding sphere and normal cone of every meshlet.",
        1,
        1,
        {
            {"max_vertices", "Max Vertices / Meshlet", "Meshlet vertex cap (typically 64)", int64_t{64}},
            {"max_triangles", "Max Triangles / Meshlet", "Meshlet triangle cap (typically 64 or 124)", int64_t{64}},
            {"terrain_stride", "Terrain Stride", "Grid stride when converting heightfield to mesh", int64_t{4}},
            {"meshlet_file", "Meshlet Table File", "Optional JSON file receiving the meshlet table (empty = none)", std::string("")},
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

            MeshletMesh built;
            std::string why;
            if (!build_meshlets(*mesh, max_v, max_t, built, why)) {
                res.error = "mesh.build_meshlets: " + why;
                return res;
            }
            built.mesh->material_name = mesh->material_name;
            built.mesh->residency = BufferResidency::CpuOnly;
            const std::size_t meshlet_count = built.meshlets.size();

            const std::string table = param_str(node, "meshlet_file", "");
            if (!table.empty()) {
                const std::filesystem::path path = path_from_utf8(table);
                if (path.has_parent_path() && !make_directory(path.parent_path(), "mesh.build_meshlets", res.error)) return res;
                JsonFile file(path);
                file.text("{\"schema\":\"seedxel.meshlets.v1\",\"max_vertices\":" + std::to_string(max_v) +
                          ",\"max_triangles\":" + std::to_string(max_t) + ",\"meshlets\":[\n");
                file.items(meshlet_count, 512, [&](std::string& out, std::size_t i) {
                    const Meshlet& m = built.meshlets[i];
                    out += "{\"first_index\":" + std::to_string(m.first_index) + ",\"index_count\":" + std::to_string(m.index_count) +
                           ",\"vertex_count\":" + std::to_string(m.vertex_count) + ",\"center_m\":";
                    put_json(out, m.center);
                    out += ",\"radius_m\":";
                    put_json(out, m.radius);
                    out += ",\"cone_axis\":";
                    put_json(out, m.cone_axis);
                    out += ",\"cone_cutoff\":";
                    put_json(out, m.cone_cutoff);
                    out += "}";
                });
                file.text("]}\n");
                if (!file.close(why)) {
                    res.error = "mesh.build_meshlets: " + why;
                    return res;
                }
                res.written_files.push_back(path_to_utf8(path));
                res.output.metadata["meshlet_file"] = path_to_utf8(path);
            }

            auto metadata = std::move(res.output.metadata);
            res.output = inputs[0];
            for (auto& [key, value] : metadata) res.output.metadata[key] = std::move(value);
            const std::size_t triangles = built.mesh->triangle_count();
            res.output.mesh = std::move(built.mesh);
#ifdef SEEDXEL_HAS_CYPRISM
            res.output.metadata["used_cyprism"] = "true";
#else
            res.output.metadata["used_cyprism"] = "false";
#endif
            res.output.metadata["meshlet_count"] = std::to_string(meshlet_count);
            res.output.metadata["meshlet_avg_tris"] =
                std::to_string(meshlet_count > 0 ? static_cast<double>(triangles) / static_cast<double>(meshlet_count) : 0.0);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
