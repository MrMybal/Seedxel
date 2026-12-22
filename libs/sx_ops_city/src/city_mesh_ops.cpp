#include "sx/ops/city_ops.hpp"

#include "building_solver.hpp"

#include "sx/core/paths.hpp"
#include "sx/core/parallel.hpp"
#include "sx/io/exchange.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace sx::ops {

void register_city_mesh_operators(graph::OperatorRegistry& reg);

namespace {

constexpr float kUvPerMetre = 0.25f;
// InstancePrototype::stratum of modular kit pieces (0 = canopy, 1 = shrub, 2 = ground / rock are foliage strata).
constexpr uint32_t kModularPieceStratum = 3u;

Vec3f floor_finish_color(const std::string& finish) {
    if (finish == "parquet") return {0.52f, 0.36f, 0.21f};
    if (finish == "wood") return {0.46f, 0.34f, 0.22f};
    if (finish == "tiles") return {0.74f, 0.75f, 0.74f};
    if (finish == "carpet") return {0.30f, 0.34f, 0.42f};
    if (finish == "stone") return {0.66f, 0.62f, 0.55f};
    if (finish == "vinyl") return {0.60f, 0.56f, 0.48f};
    return {0.52f, 0.52f, 0.51f};
}

void append_flat_polygon(SolidMesh& m, const std::vector<Vec3f>& ring, const Vec3f& color) {
    if (ring.size() < 3) return;
    const uint32_t base = static_cast<uint32_t>(m.positions.size());
    for (const auto& p : ring) {
        m.positions.push_back(p);
        m.normals.push_back({0.0f, 1.0f, 0.0f});
        m.uvs.push_back({p.x, p.z});
        m.colors.push_back(color);
    }
    // A ring that is counter-clockwise in (x, z) turns clockwise seen from above.
    for (uint32_t i = 1; i + 1 < static_cast<uint32_t>(ring.size()); ++i) {
        m.indices.push_back(base);
        m.indices.push_back(base + i + 1u);
        m.indices.push_back(base + i);
    }
}

void append_floor_finishes(SolidMesh& m, const BuildingSpec& b) {
    for (const auto& fp : b.floorplans) {
        for (const auto& room : fp.rooms) {
            if (room.type == RoomType::Stairwell || room.type == RoomType::Elevator || room.type == RoomType::Attic) continue;
            std::vector<Vec3f> ring = room.polygon;
            if (ring.size() < 3) {
                ring = {b.local_to_world({room.min_x, 0, room.min_z}), b.local_to_world({room.max_x, 0, room.min_z}),
                        b.local_to_world({room.max_x, 0, room.max_z}), b.local_to_world({room.min_x, 0, room.max_z})};
            }
            for (auto& p : ring) p.y = fp.elevation_y + 0.012f;
            append_flat_polygon(m, ring, floor_finish_color(room.floor_finish));
        }
    }
}

void append_site(SolidMesh& m, const CityLayout& city) {
    const Vec3f asphalt{0.17f, 0.17f, 0.18f}, paint{0.86f, 0.86f, 0.84f}, cobble{0.40f, 0.38f, 0.35f}, stone{0.50f, 0.47f, 0.42f};
    for (const auto& p : city.parking_lots) {
        const float c = std::cos(p.yaw_rad), s = std::sin(p.yaw_rad);
        auto rect = [&](float x0, float x1, float z0, float z1, float up, const Vec3f& color) {
            auto at = [&](float x, float z) { return Vec3f{p.center.x + x * c - z * s, p.center.y + up, p.center.z + x * s + z * c}; };
            append_flat_polygon(m, {at(x0, z0), at(x1, z0), at(x1, z1), at(x0, z1)}, color);
        };
        const float hw = p.width_m * 0.5f, hd = p.depth_m * 0.5f;
        rect(-hw, hw, -hd, hd, 0.02f, asphalt);
        const uint32_t per_row = p.stall_count / 2u;
        for (uint32_t i = 0; i <= per_row; ++i) {
            const float x = -hw + p.width_m * static_cast<float>(i) / static_cast<float>(std::max(1u, per_row));
            rect(std::max(-hw, x - 0.05f), std::min(hw, x + 0.05f), -hd, -hd + 5.0f, 0.035f, paint);
            rect(std::max(-hw, x - 0.05f), std::min(hw, x + 0.05f), hd - 5.0f, hd, 0.035f, paint);
        }
    }
    for (const auto& a : city.alleys) {
        for (std::size_t i = 0; i + 1 < a.samples.size(); ++i) {
            const Vec3f &p = a.samples[i], &q = a.samples[i + 1];
            const float dx = q.x - p.x, dz = q.z - p.z, l = std::max(1e-4f, std::sqrt(dx * dx + dz * dz));
            const Vec3f side{-dz / l * a.width_m * 0.5f, 0.0f, dx / l * a.width_m * 0.5f}, up{0.0f, 0.05f, 0.0f};
            append_flat_polygon(m, {p - side + up, q - side + up, q + side + up, p + side + up}, cobble);
        }
    }
    for (const auto& w : city.retaining_walls) {
        const float dx = w.end.x - w.start.x, dz = w.end.z - w.start.z, l = std::sqrt(dx * dx + dz * dz);
        if (l < 0.1f) continue;
        const float top = std::max(w.start.y, w.end.y), h = top - w.bottom_y;
        StructuralElement e;
        e.world_center = {(w.start.x + w.end.x) * 0.5f, (top + w.bottom_y) * 0.5f, (w.start.z + w.end.z) * 0.5f};
        e.yaw_rad = std::atan2(dz, dx);
        e.half_extents = {l * 0.5f, h * 0.5f, w.thickness_m * 0.5f};
        const float rise = (w.end.y - w.start.y) / l, norm = std::sqrt(1.0f + rise * rise);
        if (std::abs(rise) > 1e-3f) {
            const Vec3f n{-rise / norm, 1.0f / norm, 0.0f};
            e.clip_planes.push_back({n, ((w.start.y + w.end.y) * 0.5f - e.world_center.y) * n.y});
        }
        append_structural_element(m, e, stone);
    }
}

struct MeshColumns {
    std::shared_ptr<std::vector<Vec3f>> pos = std::make_shared<std::vector<Vec3f>>();
    std::shared_ptr<std::vector<Vec3f>> nrm = std::make_shared<std::vector<Vec3f>>();
    std::shared_ptr<std::vector<Vec3f>> col = std::make_shared<std::vector<Vec3f>>();
    std::shared_ptr<std::vector<Vec2f>> uvs = std::make_shared<std::vector<Vec2f>>();
    std::shared_ptr<std::vector<uint32_t>> idx = std::make_shared<std::vector<uint32_t>>();

    std::shared_ptr<PolyMesh> finish(std::string material) {
        auto mesh = std::make_shared<PolyMesh>();
        mesh->positions = std::move(pos);
        mesh->normals = std::move(nrm);
        mesh->colors = std::move(col);
        mesh->uvs = std::move(uvs);
        mesh->indices = std::move(idx);
        mesh->material_name = std::move(material);
        mesh->residency = BufferResidency::CpuOnly;
        return mesh;
    }
};

// Kit pieces that can stand in for a role of the generator, best first.
struct RoleAliases {
    const char* role;
    std::initializer_list<const char*> names;
    bool any_wall; // Falls back to any wall piece rather than leaving a hole in the facade
};

const RoleAliases kRoleAliases[] = {
    {"wall_window", {"wall_window", "window", "facade_window"}, true},
    {"wall_door", {"wall_door", "door", "entrance", "facade_door"}, true},
    {"wall_arcade", {"wall_arcade", "arcade", "shopfront", "storefront", "wall_window", "window"}, true},
    {"wall_solid", {"wall_solid", "wall", "wall_blank"}, true},
    {"floor_slab", {"floor_slab", "floor", "slab"}, false},
    {"roof_slab", {"roof_slab", "roof_flat", "roof"}, false},
    {"roof_pitched", {"roof_pitched", "roof_gable", "roof_hip", "roof"}, false},
    {"roof_mansard", {"roof_mansard", "mansard", "roof"}, false},
    {"roof_sawtooth", {"roof_sawtooth", "sawtooth", "roof"}, false},
    {"roof_dome", {"roof_dome", "dome", "roof"}, false},
    {"roof_dormer", {"roof_dormer", "dormer"}, false},
    {"balcony_slab", {"balcony_slab", "balcony"}, false},
    {"pilaster", {"pilaster", "column", "pillar"}, false},
    {"corner_turret", {"corner_turret", "turret", "tower"}, false},
    {"stair_flight", {"stair_flight", "stair", "stairs"}, false},
    {"stair_landing", {"stair_landing", "landing", "floor_slab", "slab"}, false},
    {"interior_partition", {"interior_partition", "partition", "wall_interior", "wall_solid", "wall"}, false},
    {"core_wall", {"core_wall", "interior_partition", "partition", "wall_solid", "wall"}, false},
    {"partition_door", {"partition_door", "interior_door", "door_interior"}, false},
};

const char* zone_name(BuildingZone z) {
    switch (z) {
        case BuildingZone::Downtown: return "Downtown";
        case BuildingZone::Commercial: return "Commercial";
        case BuildingZone::Residential: return "Residential";
        case BuildingZone::Industrial: return "Industrial";
        case BuildingZone::Historic: return "Historic";
        default: return "Park";
    }
}

// Error text for a rule set that names an unknown zone, rule or value; empty when it is valid.
std::string check_cga_rules(const nlohmann::json& rules) {
    if (!rules.is_object()) return "cga_rules_json must be an object {zone: {rule: value}}";
    struct Rule { const char* name; std::initializer_list<const char*> values; };
    static const Rule known[] = {
        {"ground", {"arcade", "none"}},
        {"mid", {"balcony", "none"}},
        {"attic", {"mansard_dormers", "mansard", "none"}},
        {"corner", {"turret", "none"}},
        {"material", {"concrete", "brick", "wood", "glass"}},
    };
    for (const auto& [zone, set] : rules.items()) {
        bool zone_ok = false;
        for (int z = 0; z <= static_cast<int>(BuildingZone::Historic); ++z) zone_ok = zone_ok || zone == zone_name(static_cast<BuildingZone>(z));
        if (!zone_ok) return "unknown zone '" + zone + "' (expected Downtown, Commercial, Residential, Industrial, Park or Historic)";
        if (!set.is_object()) return "the rules of zone '" + zone + "' must be an object";
        for (const auto& [name, value] : set.items()) {
            const Rule* rule = nullptr;
            for (const auto& k : known) {
                if (name == k.name) rule = &k;
            }
            if (!rule) return "unknown rule '" + name + "' in zone '" + zone + "' (expected ground, mid, attic, corner or material)";
            std::string expected;
            bool value_ok = false;
            for (const char* v : rule->values) {
                expected += (expected.empty() ? "" : ", ") + std::string(v);
                value_ok = value_ok || (value.is_string() && value.get<std::string>() == v);
            }
            if (!value_ok) return "invalid value " + value.dump() + " for rule '" + name + "' in zone '" + zone + "' (expected " + expected + ")";
        }
    }
    return {};
}

} // namespace

void register_city_mesh_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    registry.register_op({
        "city.to_mesh",
        "City",
        "Builds one coloured triangle mesh of all the standing buildings: foundations, facades with real openings and glazing, pierced floor slabs, roofs, balconies, partitions with doorways, stairs and furniture, plus the car parks, alleys and retaining walls. The solids of a building are those of build_structural_elements().",
        1,
        1,
        {
            {"include_interiors", "Include Interiors", "Partitions, stairs, floor finishes and furniture", true},
            {"pierce_openings", "Pierce 3D Openings", "Real door and window holes in the facades; off = plain walls", true},
            {"include_glazing", "Include Glazing", "Glass panes in the windows", true},
            {"include_furniture", "Include Furniture", "Furniture and ceiling lights (needs include_interiors)", true},
            {"include_finishes", "Include Floor Finishes", "Thin coloured floor of every room (needs include_interiors)", true},
            {"include_site", "Include Site", "Car parks, alleys and retaining walls", true},
            {"max_triangles", "Max Triangles", "Above this estimate the furniture, then the floor finishes, then the interiors are left out, and metadata city_mesh_left_out names them; 0 = no limit. A million triangles takes about 100 MB", int64_t{12000000}},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "city.to_mesh requires a CityLayout on input 0";
                return res;
            }
            const CityLayout& city = *inputs[0].city;
            BuildingSolidOptions options;
            options.interiors = param_bool(node, "include_interiors", true);
            options.pierce_openings = param_bool(node, "pierce_openings", true);
            options.glazing = param_bool(node, "include_glazing", true) && options.pierce_openings;
            options.furniture = param_bool(node, "include_furniture", true);
            bool finishes = options.interiors && param_bool(node, "include_finishes", true);
            const std::size_t n = city.buildings.size();

            std::string left_out;
            const double max_triangles = static_cast<double>(std::max<int64_t>(0, param_i64(node, "max_triangles", 12000000)));
            if (max_triangles > 0.0) {
                // Extrapolated from buildings spread over the city.
                const std::size_t samples = std::min<std::size_t>(n, 96);
                const auto estimate = [&] {
                    std::vector<std::size_t> indices(samples, 0);
                    parallel_for(0, samples, 4, [&](std::size_t begin, std::size_t end) {
                        for (std::size_t k = begin; k < end; ++k) {
                            const BuildingSpec& b = city.buildings[k * n / samples];
                            if (b.is_destroyed) continue;
                            SolidMesh m;
                            visit_building_solids(b, options, [&](const StructuralElement& e, const Vec3f& color) { append_structural_element(m, e, color); });
                            if (finishes) append_floor_finishes(m, b);
                            indices[k] = m.indices.size();
                        }
                    });
                    double sum = 0.0;
                    for (const std::size_t i : indices) sum += static_cast<double>(i);
                    return sum / 3.0 * static_cast<double>(n) / static_cast<double>(samples);
                };
                const auto drop = [&](bool& flag, const char* name) {
                    if (!flag || estimate() <= max_triangles) return;
                    flag = false;
                    left_out += (left_out.empty() ? "" : ", ") + std::string(name);
                };
                if (options.interiors) drop(options.furniture, "furniture");
                drop(finishes, "finishes");
                drop(options.interiors, "interiors");
            }

            constexpr std::size_t kGrain = 8;
            const std::size_t chunks = (n + kGrain - 1) / kGrain;
            std::vector<SolidMesh> parts(chunks + 1);
            parallel_for(0, n, kGrain, [&](std::size_t begin, std::size_t end) {
                SolidMesh& m = parts[begin / kGrain];
                std::size_t modules = 0;
                for (std::size_t i = begin; i < end; ++i) modules += city.buildings[i].placements.size();
                m.positions.reserve(modules * 70u);
                m.normals.reserve(modules * 70u);
                m.uvs.reserve(modules * 70u);
                m.colors.reserve(modules * 70u);
                m.indices.reserve(modules * 105u);
                for (std::size_t i = begin; i < end; ++i) {
                    const BuildingSpec& b = city.buildings[i];
                    if (b.is_destroyed) continue;
                    visit_building_solids(b, options, [&](const StructuralElement& e, const Vec3f& color) { append_structural_element(m, e, color); });
                    if (finishes) append_floor_finishes(m, b);
                }
            });
            if (param_bool(node, "include_site", true)) append_site(parts[chunks], city);

            std::vector<std::size_t> v0(parts.size() + 1, 0), i0(parts.size() + 1, 0);
            for (std::size_t k = 0; k < parts.size(); ++k) {
                v0[k + 1] = v0[k] + parts[k].positions.size();
                i0[k + 1] = i0[k] + parts[k].indices.size();
            }
            if (v0.back() > UINT32_MAX) {
                res.error = "city.to_mesh: more than 2^32 vertices, disable include_interiors or lower max_buildings";
                return res;
            }
            MeshColumns out;
            out.pos->resize(v0.back());
            out.nrm->resize(v0.back());
            out.col->resize(v0.back());
            out.uvs->resize(v0.back());
            out.idx->resize(i0.back());
            parallel_for(0, parts.size(), 1, [&](std::size_t begin, std::size_t end) {
                for (std::size_t k = begin; k < end; ++k) {
                    SolidMesh part = std::move(parts[k]);
                    const auto at = static_cast<std::ptrdiff_t>(v0[k]);
                    std::copy(part.positions.begin(), part.positions.end(), out.pos->begin() + at);
                    std::copy(part.normals.begin(), part.normals.end(), out.nrm->begin() + at);
                    std::copy(part.colors.begin(), part.colors.end(), out.col->begin() + at);
                    for (std::size_t i = 0; i < part.uvs.size(); ++i) (*out.uvs)[v0[k] + i] = {part.uvs[i].x * kUvPerMetre, part.uvs[i].y * kUvPerMetre};
                    const uint32_t base = static_cast<uint32_t>(v0[k]);
                    for (std::size_t i = 0; i < part.indices.size(); ++i) (*out.idx)[i0[k] + i] = base + part.indices[i];
                }
            });

            res.output = inputs[0];
            res.output.mesh = out.finish("SeedxelCity");
            if (!left_out.empty()) res.output.metadata["city_mesh_left_out"] = left_out;
            res.ok = true;
            return res;
        },
        nullptr,
    });

    registry.register_op({
        "city.assemble_modular_kit",
        "City",
        "Dresses the buildings with external modular meshes (.sxkit.json or folder of .glb/.fbx/.obj/.blend): every facade bay, slab, roof, balcony... becomes one kit piece fitted to the module, as a baked mesh and as instances with a real prototype mesh and a non-uniform scale. Pieces are found by id or tag, common synonyms included; modules without a matching piece are counted in modular_kit_unmatched_modules.",
        1,
        1,
        {
            {"kit_path", "Kit Path (.sxkit.json or Dir)", "Path to a .sxkit.json manifest or directory of .glb/.fbx/.obj/.blend modular assets", std::string{}},
            {"max_buildings", "Max Assembled Buildings", "Number of standing buildings to assemble, for memory safety (0 = all)", int64_t{64}},
            {"include_interiors", "Include Interiors", "Also assemble interior partitions/stairs when kit provides them", false},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "city.assemble_modular_kit requires a CityLayout on input 0";
                return res;
            }
            const std::string kit_path = param_str(node, "kit_path", "");
            const std::size_t max_b = static_cast<std::size_t>(std::max<int64_t>(0, param_i64(node, "max_buildings", 64)));
            const bool include_int = param_bool(node, "include_interiors", false);

            ModularKit kit;
            if (!kit_path.empty()) {
                std::error_code ec;
                std::string kerr;
                const bool is_dir = std::filesystem::is_directory(path_from_utf8(kit_path), ec);
                const bool ok = is_dir ? io::load_modular_kit_directory(kit_path, kit, &kerr) : io::load_modular_kit(kit_path, kit, true, &kerr);
                if (!ok) {
                    res.error = "Failed to load modular kit '" + kit_path + "': " + kerr;
                    return res;
                }
            } else if (inputs[0].modular_kit && !inputs[0].modular_kit->pieces.empty()) {
                kit = *inputs[0].modular_kit;
            } else {
                res.error = "city.assemble_modular_kit requires either 'kit_path' or an upstream ModularKit";
                return res;
            }

            // The modules are appended to the upstream instances (trees, rocks...). Kit prototypes get ids after every
            // upstream one, and a stratum of their own so that foliage consumers can tell them apart.
            auto set = inputs[0].instances ? std::make_shared<InstanceSet>(*inputs[0].instances) : std::make_shared<InstanceSet>();
            const std::size_t upstream = set->positions.size();
            set->normals.resize(upstream, Vec3f{0.0f, 1.0f, 0.0f});
            set->yaw_radians.resize(upstream, 0.0f);
            set->scales.resize(upstream, 1.0f);
            set->scales3.resize(upstream, Vec3f{1.0f, 1.0f, 1.0f});
            set->prototype_ids.resize(upstream, 0u);
            set->health.resize(upstream, 1.0f);
            const bool has_tilts = !set->tilts_rad.empty(), has_ages = !set->ages_years.empty();
            if (has_tilts) set->tilts_rad.resize(upstream);
            if (has_ages) set->ages_years.resize(upstream, 0.0f);
            uint32_t next_id = static_cast<uint32_t>(set->prototypes.size());
            for (const auto& up : set->prototypes) next_id = std::max(next_id, up.id + 1u);
            for (const uint32_t pid : set->prototype_ids) next_id = std::max(next_id, pid + 1u);

            struct Piece {
                const ModularPieceDef* def = nullptr;
                std::shared_ptr<const PolyMesh> mesh; // Base centred on the origin
                Vec3f size{1.0f, 1.0f, 1.0f};
                uint32_t id = 0;
            };
            std::vector<Piece> pieces;
            for (const auto& def : kit.pieces) {
                if (!def.loaded_mesh || def.loaded_mesh->vertex_count() == 0 || def.loaded_mesh->triangle_count() == 0) continue;
                const Bounds3f box = def.loaded_mesh->compute_bounds();
                Piece p;
                p.def = &def;
                p.size = {std::max(1e-3f, box.max_pt.x - box.min_pt.x), std::max(1e-3f, box.max_pt.y - box.min_pt.y), std::max(1e-3f, box.max_pt.z - box.min_pt.z)};
                auto mesh = std::make_shared<PolyMesh>(*def.loaded_mesh);
                auto pos = std::make_shared<std::vector<Vec3f>>(*def.loaded_mesh->positions);
                const Vec3f origin{(box.min_pt.x + box.max_pt.x) * 0.5f, box.min_pt.y, (box.min_pt.z + box.max_pt.z) * 0.5f};
                for (auto& v : *pos) v = v - origin;
                mesh->positions = std::move(pos);
                p.mesh = std::move(mesh);
                p.id = next_id++;
                InstancePrototype proto;
                proto.id = p.id;
                proto.name = def.id;
                proto.category = "modular_piece";
                proto.asset_path = def.glb_path;
                proto.footprint_radius = std::max(p.size.x, p.size.z) * 0.5f;
                proto.min_scale = proto.max_scale = 1.0f;
                proto.stratum = kModularPieceStratum;
                proto.mesh = p.mesh;
                set->prototypes.push_back(std::move(proto));
                pieces.push_back(std::move(p));
            }
            if (pieces.empty()) {
                res.error = "ModularKit contains no loaded PolyMesh geometry";
                return res;
            }

            auto find_piece = [&](const std::string& name) -> const Piece* {
                for (const auto& p : pieces) {
                    if (p.def->id == name) return &p;
                }
                for (const auto& p : pieces) {
                    if (std::find(p.def->tags.begin(), p.def->tags.end(), name) != p.def->tags.end()) return &p;
                }
                return nullptr;
            };
            auto resolve_role = [&](const RoleAliases& role) -> const Piece* {
                for (const char* name : role.names) {
                    if (const Piece* p = find_piece(name)) return p;
                }
                if (!role.any_wall) return nullptr;
                for (const char* name : {"wall_solid", "wall", "wall_window", "wall_door"}) {
                    if (const Piece* p = find_piece(name)) return p;
                }
                return &pieces.front();
            };
            std::vector<std::pair<std::string, const Piece*>> roles;
            for (const auto& role : kRoleAliases) roles.push_back({role.role, resolve_role(role)});

            struct Module { const Piece* piece; const ModularPlacement* pl; };
            std::vector<Module> modules;
            std::vector<const BuildingSpec*> clipped; // Their slabs follow the walls, a rectangular piece cannot
            std::size_t unmatched = 0, assembled = 0;
            for (const auto& b : inputs[0].city->buildings) {
                if (b.is_destroyed) continue;
                if (max_b != 0 && assembled == max_b) break;
                ++assembled;
                const bool outline = !b.tiers.empty() && b.tiers.front().parts.empty();
                if (outline) clipped.push_back(&b);
                for (const auto& pl : b.placements) {
                    if (pl.is_interior && !include_int) continue;
                    if (outline && pl.piece_id == "floor_slab") continue;
                    const Piece* piece = nullptr;
                    for (const auto& r : roles) {
                        if (r.first == pl.piece_id) piece = r.second;
                    }
                    if (piece) modules.push_back({piece, &pl});
                    else ++unmatched;
                }
            }

            std::vector<std::size_t> v0(modules.size() + 1, 0), i0(modules.size() + 1, 0);
            for (std::size_t k = 0; k < modules.size(); ++k) {
                v0[k + 1] = v0[k] + modules[k].piece->mesh->vertex_count();
                i0[k + 1] = i0[k] + modules[k].piece->mesh->indices->size();
            }
            if (v0.back() > UINT32_MAX) {
                res.error = "city.assemble_modular_kit: more than 2^32 vertices, lower max_buildings";
                return res;
            }
            MeshColumns out;
            const Vec3f white{1.0f, 1.0f, 1.0f};
            out.pos->resize(v0.back());
            out.nrm->resize(v0.back());
            out.col->resize(v0.back(), white);
            out.uvs->resize(v0.back());
            out.idx->resize(i0.back());
            set->positions.resize(upstream + modules.size());
            set->normals.resize(upstream + modules.size(), Vec3f{0.0f, 1.0f, 0.0f});
            set->yaw_radians.resize(upstream + modules.size());
            set->scales.resize(upstream + modules.size(), 1.0f);
            set->scales3.resize(upstream + modules.size());
            set->prototype_ids.resize(upstream + modules.size());
            set->health.resize(upstream + modules.size(), 1.0f);
            if (has_tilts) set->tilts_rad.resize(upstream + modules.size());
            if (has_ages) set->ages_years.resize(upstream + modules.size(), 0.0f);
            parallel_for(0, modules.size(), 64, [&](std::size_t begin, std::size_t end) {
                for (std::size_t k = begin; k < end; ++k) {
                    const Piece& piece = *modules[k].piece;
                    const ModularPlacement& pl = *modules[k].pl;
                    const PolyMesh& m = *piece.mesh;
                    const Vec3f sc{std::max(0.02f, pl.scale.x) / piece.size.x, std::max(0.02f, pl.scale.y) / piece.size.y, std::max(0.02f, pl.scale.z) / piece.size.z};
                    const float c = std::cos(pl.yaw_rad), s = std::sin(pl.yaw_rad);
                    const std::size_t count = m.positions->size();
                    const bool has_n = m.normals && m.normals->size() == count, has_uv = m.uvs && m.uvs->size() == count;
                    const bool has_c = m.colors && m.colors->size() == count;
                    for (std::size_t i = 0; i < count; ++i) {
                        const Vec3f& p = (*m.positions)[i];
                        const float x = p.x * sc.x, z = p.z * sc.z;
                        (*out.pos)[v0[k] + i] = {pl.world_pos.x + x * c - z * s, pl.world_pos.y + p.y * sc.y, pl.world_pos.z + x * s + z * c};
                        Vec3f n{0.0f, 1.0f, 0.0f};
                        if (has_n) { // Inverse scale, then the same rotation
                            const Vec3f& q = (*m.normals)[i];
                            const Vec3f l{q.x / sc.x, q.y / sc.y, q.z / sc.z};
                            n = normalize(Vec3f{l.x * c - l.z * s, l.y, l.x * s + l.z * c});
                        }
                        (*out.nrm)[v0[k] + i] = n;
                        if (has_uv) (*out.uvs)[v0[k] + i] = (*m.uvs)[i];
                        if (has_c) (*out.col)[v0[k] + i] = (*m.colors)[i];
                    }
                    const uint32_t base = static_cast<uint32_t>(v0[k]);
                    for (std::size_t i = 0; i < m.indices->size(); ++i) (*out.idx)[i0[k] + i] = base + (*m.indices)[i];
                    const std::size_t at = upstream + k;
                    set->positions[at] = pl.world_pos;
                    set->yaw_radians[at] = pl.yaw_rad;
                    set->scales3[at] = sc;
                    set->prototype_ids[at] = piece.id;
                }
            });

            SolidMesh slabs;
            BuildingSolidOptions slab_only;
            slab_only.interiors = false;
            for (const BuildingSpec* b : clipped) {
                visit_building_solids(*b, slab_only, [&](const StructuralElement& e, const Vec3f& color) {
                    if ((e.kind == StructuralKind::FloorSlab && e.load_bearing)) append_structural_element(slabs, e, color);
                });
            }
            const uint32_t slab_base = static_cast<uint32_t>(out.pos->size());
            out.pos->insert(out.pos->end(), slabs.positions.begin(), slabs.positions.end());
            out.nrm->insert(out.nrm->end(), slabs.normals.begin(), slabs.normals.end());
            out.col->insert(out.col->end(), slabs.colors.begin(), slabs.colors.end());
            out.uvs->insert(out.uvs->end(), slabs.uvs.begin(), slabs.uvs.end());
            for (const uint32_t i : slabs.indices) out.idx->push_back(slab_base + i);

            res.output = inputs[0];
            const std::string kit_name = kit.name;
            res.output.modular_kit = std::make_shared<ModularKit>(std::move(kit));
            res.output.mesh = out.finish("SeedxelModularKit_" + kit_name);
            res.output.instances = std::move(set);
            res.output.metadata["modular_kit_modules_assembled"] = std::to_string(modules.size());
            res.output.metadata["modular_kit_unmatched_modules"] = std::to_string(unmatched);
            res.output.metadata["modular_kit_buildings"] = std::to_string(assembled);
            res.output.metadata["modular_kit_prototypes"] = std::to_string(pieces.size());
            res.output.metadata["modular_kit_instances"] = std::to_string(modules.size());
            res.output.metadata["modular_kit_upstream_instances"] = std::to_string(upstream);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    registry.register_op({
        "city.apply_cga_grammar",
        "City",
        "Restyles the facades and roofs per zone from a JSON rule set: {zone: {ground: arcade|none, mid: balcony|none, attic: mansard_dormers|mansard|none, corner: turret|none, material: concrete|brick|wood|glass}}. Turrets go to buildings at a street corner; 'attic: none' removes dormers and keeps the roof; a building with a usable attic keeps a roof that holds it. Civic buildings are left alone.",
        1,
        1,
        {
            {"cga_rules_json", "CGA Rules JSON", "JSON object mapping zone names ('Downtown','Commercial','Residential','Industrial','Historic') to facade rules",
             std::string("{\"Historic\":{\"ground\":\"arcade\",\"mid\":\"balcony\",\"attic\":\"mansard_dormers\",\"corner\":\"turret\"},\"Commercial\":{\"ground\":\"arcade\",\"attic\":\"mansard_dormers\"}}")},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "city.apply_cga_grammar requires a CityLayout on input 0";
                return res;
            }
            nlohmann::json rules;
            try {
                rules = nlohmann::json::parse(param_str(node, "cga_rules_json", "{}"));
            } catch (const std::exception& e) {
                res.error = std::string("Invalid cga_rules_json: ") + e.what();
                return res;
            }
            if (const std::string bad = check_cga_rules(rules); !bad.empty()) {
                res.error = "city.apply_cga_grammar: " + bad;
                return res;
            }

            const auto& source = *inputs[0].city;
            std::vector<std::size_t> matching;
            for (std::size_t i = 0; i < source.buildings.size(); ++i) {
                const BuildingSpec& b = source.buildings[i];
                if (!b.is_destroyed && b.civic_kind == CivicLandmarkKind::None && rules.contains(zone_name(b.zone)) && !rules[zone_name(b.zone)].empty()) {
                    matching.push_back(i);
                }
            }
            res.output = inputs[0];
            if (!matching.empty()) {
                auto city = std::make_shared<CityLayout>(source);
                for (const std::size_t i : matching) {
                    BuildingSpec& b = city->buildings[i];
                    const auto& r = rules[zone_name(b.zone)];
                    auto value = [&](const char* key) { return r.contains(key) ? r[key].get<std::string>() : std::string{}; };
                    const std::string ground = value("ground"), mid = value("mid"), attic = value("attic"), corner = value("corner"), material = value("material");
                    if (!ground.empty()) b.has_ground_arcades = ground == "arcade";
                    if (!mid.empty()) b.has_balconies = mid == "balcony";
                    if (!material.empty()) b.facade_material = material;
                    if (attic == "none") {
                        b.has_dormers = false;
                    } else if (!attic.empty()) {
                        if (!b.has_attic) b.roof_style = RoofStyle::Mansard;
                        b.has_dormers = attic == "mansard_dormers" && b.roof_style == RoofStyle::Mansard;
                    }
                    if (!corner.empty()) b.has_corner_turret = corner == "turret" && b.is_corner && b.corner_vertex >= 0;
                    dress_building(b);
                }
                res.output.city = std::move(city);
            }
            res.output.metadata["cga_styled_buildings"] = std::to_string(matching.size());
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
