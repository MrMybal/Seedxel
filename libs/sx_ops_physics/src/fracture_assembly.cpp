#include "destruction_sim.hpp"
#include "mesh_cut.hpp"

#include "sx/core/building_geometry.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <queue>
#include <unordered_map>
#include <utility>

namespace sx::ops::detail {

namespace {

struct PieceSource {
    std::string material;
    StructuralKind kind = StructuralKind::ExteriorWall;
    uint32_t structure = 0;
    uint32_t cluster = 0;
    Vec3f color{-1.0f, -1.0f, -1.0f}; // Of the outside; negative = default of the material
};

float piece_noise(const FractureSettings& cfg, const MaterialPalette& pal, const Vec3f& he) {
    // The relief may not come out on the other side of a thin element.
    return std::min(resolve_interior_noise(cfg.interior_noise_m, pal), 0.4f * std::min({he.x, he.y, he.z}));
}

// `poly` is in world orientation, relative to the ground centre of its structure.
bool make_piece(ConvexPoly3D poly, const PieceSource& src, const FractureSettings& cfg, const Vec3f& origin,
                float min_mass, FracturePiece& fp, ConvexPoly3D& out_poly, PieceMeshStats& stats) {
    Vec3f com{}, he{};
    float vol = 0.0f;
    std::vector<Vec3f> hull;
    compute_poly_stats(poly, com, he, vol, hull);
    if (vol < (src.material == "glass" ? 1e-4f : kMinPieceVolumeM3)) return false;
    translate_polyhedron(poly, com * -1.0f);
    MaterialPalette pal = get_material_palette(src.material);
    if (src.color.x >= 0.0f) pal.exterior_col = src.color;
    fp.exterior_color = src.color;
    fp.material = src.material;
    fp.structural_kind = src.kind;
    fp.cluster_id = src.cluster;
    fp.half_extents = he;
    fp.mass_kg = std::max(min_mass, vol * pal.density_kg_m3);
    fp.initial_pos = origin + com;
    fp.final_pos = fp.initial_pos;
    fp.convex_hull_points = std::move(hull);
    fp.has_rebar = false;
    const bool rebar = cfg.rebar && src.material == "concrete" && src.kind != StructuralKind::Furniture;
    stats = build_piece_mesh_from_poly(poly, com, pal, piece_noise(cfg, pal, he), rebar, cfg.seed, fp);
    if (fp.local_indices.empty()) return false;
    out_poly = std::move(poly);
    return true;
}

void push_piece(Assembly& out, FracturePiece fp, ConvexPoly3D poly, const PieceMeshStats& stats, uint32_t structure, bool can_split) {
    fp.id = static_cast<uint32_t>(out.pieces.size());
    fp.building_index = out.structures[structure].building_index;
    out.pieces.push_back(std::move(fp));
    out.polys.push_back(std::move(poly));
    out.mesh_stats.push_back(stats);
    out.structure_of.push_back(structure);
    out.can_split.push_back(can_split ? 1u : 0u);
}

struct LocalBox {
    Vec3f mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
    void add(const Vec3f& p) {
        mn = {std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z)};
        mx = {std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z)};
    }
};

float box_gap(const LocalBox& a, const LocalBox& b) {
    const Vec3f g{std::max({0.0f, a.mn.x - b.mx.x, b.mn.x - a.mx.x}), std::max({0.0f, a.mn.y - b.mx.y, b.mn.y - a.mx.y}),
                  std::max({0.0f, a.mn.z - b.mx.z, b.mn.z - a.mx.z})};
    return len3(g);
}

// Bonds pieces [first, end) of one structure whose boxes, in the frame of the structure, touch within `pad`; then ties
// every part that no chain of bonds links to the foundation to its nearest neighbour, so the building stands at rest.
void bond_pieces(Assembly& out, std::size_t first, const Structure& s, const FractureSettings& cfg, float pad) {
    const std::size_t n = out.pieces.size() - first;
    if (n == 0) return;
    const float c = std::cos(s.yaw_rad), sn = std::sin(s.yaw_rad);
    std::vector<LocalBox> boxes(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& p = out.pieces[first + i];
        for (const auto& h : p.convex_hull_points) boxes[i].add(rotate_yaw(p.initial_pos - s.base_center + h, c, -sn));
    }
    auto bond = [&](std::size_t i, std::size_t j) {
        const LocalBox &a = boxes[i], &b = boxes[j];
        std::array<float, 3> o{std::min(a.mx.x, b.mx.x) - std::max(a.mn.x, b.mn.x), std::min(a.mx.y, b.mx.y) - std::max(a.mn.y, b.mn.y),
                               std::min(a.mx.z, b.mx.z) - std::max(a.mn.z, b.mn.z)};
        for (auto& v : o) v = std::max(v, 0.02f);
        std::sort(o.begin(), o.end());
        const auto &pa = out.pieces[first + i], &pb = out.pieces[first + j];
        const float mult = std::min(get_material_palette(pa.material).glue_mult, get_material_palette(pb.material).glue_mult);
        const uint32_t key = static_cast<uint32_t>(first + i) * 65537u + static_cast<uint32_t>(first + j);
        const float jitter = 0.78f + 0.44f * hash_unit_f32(cfg.seed, key, 9u);
        out.constraints.push_back({static_cast<uint32_t>(first + i), static_cast<uint32_t>(first + j), cfg.glue_strength_n * mult * jitter, false});
        out.contact_area_m2.push_back(o[1] * o[2]);
    };

    constexpr float kCell = 2.5f;
    auto cell_key = [](int x, int y, int z) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(x + 1048576)) << 42) ^ (static_cast<uint64_t>(static_cast<uint32_t>(y + 1048576)) << 21) ^
               static_cast<uint64_t>(static_cast<uint32_t>(z + 1048576));
    };
    auto for_cells = [&](const LocalBox& b, float grow, auto&& fn) {
        for (int z = static_cast<int>(std::floor((b.mn.z - grow) / kCell)); z <= static_cast<int>(std::floor((b.mx.z + grow) / kCell)); ++z)
            for (int y = static_cast<int>(std::floor((b.mn.y - grow) / kCell)); y <= static_cast<int>(std::floor((b.mx.y + grow) / kCell)); ++y)
                for (int x = static_cast<int>(std::floor((b.mn.x - grow) / kCell)); x <= static_cast<int>(std::floor((b.mx.x + grow) / kCell)); ++x)
                    fn(cell_key(x, y, z));
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
    std::vector<uint32_t> near;
    for (std::size_t i = 0; i < n; ++i) {
        near.clear();
        for_cells(boxes[i], pad, [&](uint64_t k) {
            const auto it = grid.find(k);
            if (it != grid.end()) near.insert(near.end(), it->second.begin(), it->second.end());
        });
        std::sort(near.begin(), near.end());
        near.erase(std::unique(near.begin(), near.end()), near.end());
        for (uint32_t j : near) {
            const LocalBox &a = boxes[i], &b = boxes[j];
            if (a.mn.x - b.mx.x <= pad && b.mn.x - a.mx.x <= pad && a.mn.y - b.mx.y <= pad && b.mn.y - a.mx.y <= pad &&
                a.mn.z - b.mx.z <= pad && b.mn.z - a.mx.z <= pad) {
                bond(j, i);
            }
        }
        for_cells(boxes[i], 0.0f, [&](uint64_t k) { grid[k].push_back(static_cast<uint32_t>(i)); });
    }

    std::vector<std::vector<uint32_t>> adj(n);
    for (const auto& k : out.constraints) {
        if (k.piece_a < first) continue;
        adj[k.piece_a - first].push_back(static_cast<uint32_t>(k.piece_b - first));
        adj[k.piece_b - first].push_back(static_cast<uint32_t>(k.piece_a - first));
    }
    std::vector<uint8_t> held(n, 0u);
    std::queue<uint32_t> q;
    auto flood = [&]() {
        while (!q.empty()) {
            const uint32_t u = q.front();
            q.pop();
            for (uint32_t v : adj[u]) if (!held[v]) { held[v] = 1u; q.push(v); }
        }
    };
    for (std::size_t i = 0; i < n; ++i) if (out.pieces[first + i].is_static_anchor) { held[i] = 1u; q.push(static_cast<uint32_t>(i)); }
    flood();
    for (std::size_t i = 0; i < n; ++i) {
        if (held[i]) continue;
        // The closest pair between the floating part containing i and the held part.
        std::vector<uint32_t> part{static_cast<uint32_t>(i)};
        std::vector<uint8_t> in_part(n, 0u);
        in_part[i] = 1u;
        for (std::size_t k = 0; k < part.size(); ++k)
            for (uint32_t v : adj[part[k]]) if (!in_part[v]) { in_part[v] = 1u; part.push_back(v); }
        float best = std::numeric_limits<float>::max();
        std::size_t bi = i, bj = n;
        for (uint32_t u : part) {
            for (std::size_t v = 0; v < n; ++v) {
                if (!held[v]) continue;
                const float g = box_gap(boxes[u], boxes[v]);
                if (g < best) { best = g; bi = u; bj = v; }
            }
        }
        if (bj == n) { out.pieces[first + i].is_static_anchor = true; held[i] = 1u; q.push(static_cast<uint32_t>(i)); flood(); continue; }
        bond(std::min(bi, bj), std::max(bi, bj));
        for (uint32_t u : part) held[u] = 1u;
    }
}

Vec3f clamp_into(const Vec3f& p, const Vec3f& he) {
    return {std::clamp(p.x, -he.x, he.x), std::clamp(p.y, -he.y, he.y), std::clamp(p.z, -he.z, he.z)};
}

const DestructionEvent* nearest_event(const std::vector<DestructionEvent>& events, const Vec3f& world) {
    const DestructionEvent* best = nullptr;
    float bd = std::numeric_limits<float>::max();
    for (const auto& e : events) {
        const float d = len3(e.position - world) - e.radius_m;
        if (d < bd) { bd = d; best = &e; }
    }
    return best;
}

// 1 at the event, 0 at its radius and beyond.
float closeness(const std::vector<DestructionEvent>& events, const Vec3f& world, float reach) {
    float best = 0.0f;
    for (const auto& e : events) {
        if (e.radius_m <= 0.0f) continue;
        const float d = std::max(0.0f, len3(e.position - world) - reach);
        best = std::max(best, std::clamp(1.0f - d / e.radius_m, 0.0f, 1.0f));
    }
    return best;
}

Vec3f wood_grain(const Vec3f& he) {
    if (he.x >= he.y && he.x >= he.z) return {1.0f, 7.5f, 7.5f};
    if (he.y >= he.z) return {7.5f, 1.0f, 7.5f};
    return {7.5f, 7.5f, 1.0f};
}

} // namespace

Vec3f Structure::to_local(const Vec3f& world) const { return rotate_yaw(world - base_center, std::cos(yaw_rad), -std::sin(yaw_rad)); }
Vec3f Structure::to_world(const Vec3f& local) const { return base_center + rotate_yaw(local, std::cos(yaw_rad), std::sin(yaw_rad)); }

Structure structure_of_building(const BuildingSpec& b, int32_t index) {
    Structure s;
    s.building_index = index;
    s.base_center = b.center;
    s.yaw_rad = b.yaw_rad;
    s.floor_height = std::max(2.0f, b.floor_height_m);
    s.size = {std::max(2.0f, b.width_m), std::max(2.5f, static_cast<float>(b.floors) * b.floor_height_m), std::max(2.0f, b.depth_m)};
    s.foundation_depth = std::isfinite(b.foundation_depth_m) ? std::clamp(b.foundation_depth_m, 0.0f, 12.0f) : 0.0f;
    return s;
}

void add_shell(Assembly& out, const Structure& s, const FractureSettings& cfg, const std::vector<DestructionEvent>& events) {
    const uint32_t si = static_cast<uint32_t>(out.structures.size());
    const std::size_t first = out.pieces.size();
    out.structures.push_back(s);
    const float bw = s.size.x, bh = s.size.y, bd = s.size.z;
    const Vec3f lmin{-bw * 0.5f, 0.0f, -bd * 0.5f}, lmax{bw * 0.5f, bh, bd * 0.5f};
    const DestructionEvent* e = nearest_event(events, s.center());
    const Vec3f impact = e ? s.to_local(e->position) : Vec3f{bw * 0.28f, bh * 0.58f, bd * 0.44f};
    const bool wood = cfg.material == "wood";
    const Vec3f one{1, 1, 1}, along_x = wood ? Vec3f{7.5f, 1.0f, 1.0f} : one, along_z = wood ? Vec3f{1.0f, 1.0f, 7.5f} : one;

    const float wt = std::clamp(std::min(bw, bd) * 0.08f, 0.35f, 0.75f);
    const float st = std::clamp(bh * 0.05f, 0.30f, 0.55f);
    const int per_wall = std::max(10, static_cast<int>(cfg.target_pieces) / 5);
    const int per_slab = std::max(6, static_cast<int>(cfg.target_pieces) / 8);
    const float bottom = -s.foundation_depth, top = bh - st;
    std::vector<SlabDef> slabs{
        {{lmin.x, bottom, lmax.z - wt}, {lmax.x, top, lmax.z}, along_x, per_wall},
        {{lmin.x, bottom, lmin.z}, {lmax.x, top, lmin.z + wt}, along_x, per_wall},
        {{lmax.x - wt, bottom, lmin.z + wt}, {lmax.x, top, lmax.z - wt}, along_z, per_wall},
        {{lmin.x, bottom, lmin.z + wt}, {lmin.x + wt, top, lmax.z - wt}, along_z, per_wall},
        {{lmin.x, top, lmin.z}, {lmax.x, bh, lmax.z}, along_z, per_slab},
    };
    if (bh >= 6.5f) {
        const float fy = bh * 0.48f;
        slabs.push_back({{lmin.x + wt, fy - st * 0.45f, lmin.z + wt}, {lmax.x - wt, fy + st * 0.45f, lmax.z - wt}, along_z, std::max(5, per_slab - 2)});
    }
    const float c = std::cos(s.yaw_rad), sn = std::sin(s.yaw_rad);
    for (std::size_t k = 0; k < slabs.size(); ++k) {
        PieceSource src{cfg.material, k < 4 ? StructuralKind::ExteriorWall : (k == 4 ? StructuralKind::RoofSlab : StructuralKind::FloorSlab),
                        si, static_cast<uint32_t>(k)};
        const auto sites = generate_sites_for_slab(slabs[k], cfg.material, impact, cfg.seed, static_cast<uint32_t>(k + 1));
        for (auto& poly : compute_voronoi_cells_for_slab(slabs[k].mn, slabs[k].mx, sites, slabs[k].aniso)) {
            if (s.yaw_rad != 0.0f) yaw_polyhedron(poly, c, sn);
            FracturePiece fp;
            fp.id = static_cast<uint32_t>(out.pieces.size());
            ConvexPoly3D rel;
            PieceMeshStats stats;
            if (!make_piece(std::move(poly), src, cfg, s.base_center, 15.0f, fp, rel, stats)) continue;
            float lowest = 0.0f;
            for (const auto& h : fp.convex_hull_points) lowest = std::min(lowest, h.y);
            fp.is_static_anchor = fp.initial_pos.y + lowest - s.base_center.y <= 0.45f;
            push_piece(out, std::move(fp), std::move(rel), stats, si, true);
        }
    }
    bond_pieces(out, first, s, cfg, 0.22f);
}

void add_building(Assembly& out, const BuildingSpec& b, int32_t index, const FractureSettings& cfg, const std::vector<DestructionEvent>& events) {
    const Structure s = structure_of_building(b, index);
    std::vector<StructuralElement> elements;
    std::vector<Vec3f> colors; // Per element, those of the intact building
    if (cfg.real_structure) {
        BuildingSolidOptions options;
        options.furniture = cfg.include_furniture;
        visit_building_solids(b, options, [&](const StructuralElement& e, const Vec3f& color) { elements.push_back(e); colors.push_back(color); });
    }
    if (elements.empty()) {
        add_shell(out, s, cfg, events);
        return;
    }
    const uint32_t si = static_cast<uint32_t>(out.structures.size());
    const std::size_t first = out.pieces.size();
    out.structures.push_back(s);
    if (!cfg.own_materials) {
        for (std::size_t i = 0; i < elements.size(); ++i) {
            if (elements[i].kind == StructuralKind::Glazing || elements[i].kind == StructuralKind::Furniture) continue;
            elements[i].material = cfg.material;
            colors[i] = {-1.0f, -1.0f, -1.0f};
        }
    }
    for (auto& e : elements) if (!is_known_material(e.material)) e.material = "concrete";

    // Break up the elements near an event, in proportion to their area; keep the others whole.
    const std::size_t ne = elements.size();
    std::vector<float> weight(ne, 0.0f);
    double total = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
        const auto& e = elements[i];
        std::array<float, 3> d{e.half_extents.x, e.half_extents.y, e.half_extents.z};
        std::sort(d.begin(), d.end());
        const float near = closeness(events, e.world_center, d[2]);
        if (near <= 0.0f || e.kind == StructuralKind::Furniture) continue;
        weight[i] = 4.0f * d[1] * d[2] * near * near * (e.kind == StructuralKind::Glazing ? 3.0f : 1.0f);
        total += weight[i];
    }
    std::vector<int> sites_of(ne, 1);
    const double budget = 3.0 * cfg.target_pieces;
    for (std::size_t i = 0; i < ne; ++i) {
        if (weight[i] <= 0.0f || total <= 0.0) continue;
        const int n = static_cast<int>(std::lround(budget * weight[i] / total));
        sites_of[i] = n < 2 ? 1 : std::clamp(n, 3, 26);
    }

    // Whole elements of one module far from every event stay one piece.
    std::vector<std::vector<uint32_t>> jobs;
    std::unordered_map<uint32_t, std::size_t> job_of_group;
    for (std::size_t i = 0; i < ne; ++i) {
        if (weight[i] > 0.0f || elements[i].group_id == 0u) { jobs.push_back({static_cast<uint32_t>(i)}); continue; }
        const auto [it, fresh] = job_of_group.emplace(elements[i].group_id, jobs.size());
        if (fresh) jobs.emplace_back();
        jobs[it->second].push_back(static_cast<uint32_t>(i));
    }

    struct Made { FracturePiece fp; ConvexPoly3D poly; PieceMeshStats stats; bool can_split; };
    std::vector<std::vector<Made>> made(jobs.size());
    auto solid_of = [&](const StructuralElement& e, ConvexPoly3D& poly) {
        const float eps = std::max(1e-5f, 1e-6f * len3(e.half_extents));
        for (const auto& cp : e.clip_planes) clip_polyhedron_halfspace(poly, cp.normal * cp.distance, cp.normal, eps);
        for (auto& f : poly.faces) {
            if (!f.is_interior) continue;
            for (const auto& cp : e.clip_planes) {
                // Cuts that shape the element are part of its outside, unlike fracture cuts.
                if (dot3(f.normal, normalize(cp.normal)) > 0.9999f && std::abs(dot3(f.verts[0], cp.normal) - cp.distance) < 1e-3f) f.is_interior = false;
            }
        }
        yaw_polyhedron(poly, std::cos(e.yaw_rad), std::sin(e.yaw_rad));
        translate_polyhedron(poly, e.world_center - s.base_center);
    };
    parallel_for(0, jobs.size(), 4, [&](std::size_t b0, std::size_t b1) {
        for (std::size_t j = b0; j < b1; ++j) {
            const auto& ids = jobs[j];
            const auto& e = elements[ids[0]];
            const PieceSource src{e.material, e.kind, si, static_cast<uint32_t>(j), colors[ids[0]]};
            const Vec3f he = e.half_extents;
            if (ids.size() == 1) {
                std::vector<ConvexPoly3D> cells;
                const int n = sites_of[ids[0]];
                if (n <= 1) {
                    cells.push_back(make_box_poly(he * -1.0f, he));
                } else {
                    const DestructionEvent* ev = nearest_event(events, e.world_center);
                    const Vec3f rel = ev ? rotate_yaw(ev->position - e.world_center, std::cos(e.yaw_rad), -std::sin(e.yaw_rad)) : Vec3f{};
                    const SlabDef slab{he * -1.0f, he, e.material == "wood" ? wood_grain(he) : Vec3f{1, 1, 1}, n};
                    const auto sites = generate_sites_for_slab(slab, e.material, clamp_into(rel, he), cfg.seed, static_cast<uint32_t>(j + 1));
                    cells = compute_voronoi_cells_for_slab(slab.mn, slab.mx, sites, slab.aniso);
                }
                for (std::size_t k = 0; k < cells.size(); ++k) {
                    solid_of(e, cells[k]);
                    if (cells[k].empty()) continue;
                    Made m{};
                    m.fp.id = static_cast<uint32_t>(j * 64u + k); // Seeds the colour variation; replaced when pushed
                    m.can_split = e.kind != StructuralKind::Furniture;
                    if (make_piece(std::move(cells[k]), src, cfg, s.base_center, 1.0f, m.fp, m.poly, m.stats)) made[j].push_back(std::move(m));
                }
                continue;
            }
            // Several elements in one piece: exact render mesh, one box to collide with.
            const float c = std::cos(e.yaw_rad), sn = std::sin(e.yaw_rad);
            LocalBox box;
            std::vector<Made> parts;
            float mass = 0.0f, heaviest = 0.0f;
            Vec3f com{};
            PieceSource whole = src;
            for (uint32_t id : ids) {
                ConvexPoly3D poly = make_box_poly(elements[id].half_extents * -1.0f, elements[id].half_extents);
                solid_of(elements[id], poly);
                if (poly.empty()) continue;
                for (const auto& f : poly.faces) for (const auto& v : f.verts) box.add(rotate_yaw(v, c, -sn));
                Made m{};
                m.fp.id = static_cast<uint32_t>(j * 64u);
                if (!make_piece(std::move(poly), {elements[id].material, elements[id].kind, si, src.cluster, colors[id]}, cfg, s.base_center, 1.0f, m.fp, m.poly, m.stats)) continue;
                mass += m.fp.mass_kg;
                com = com + (m.fp.initial_pos - s.base_center) * m.fp.mass_kg;
                if (m.fp.mass_kg > heaviest) { heaviest = m.fp.mass_kg; whole.material = m.fp.material; whole.kind = m.fp.structural_kind; }
                parts.push_back(std::move(m));
            }
            if (parts.empty()) continue;
            com = com * (1.0f / mass);
            Made m{};
            m.can_split = false;
            m.poly = make_box_poly(box.mn, box.mx);
            yaw_polyhedron(m.poly, c, sn);
            translate_polyhedron(m.poly, com * -1.0f);
            Vec3f box_com{};
            float vol = 0.0f;
            compute_poly_stats(m.poly, box_com, m.fp.half_extents, vol, m.fp.convex_hull_points);
            for (auto& h : m.fp.convex_hull_points) h = h + box_com;
            m.fp.material = whole.material;
            m.fp.structural_kind = whole.kind;
            m.fp.cluster_id = src.cluster;
            m.fp.mass_kg = mass;
            m.fp.initial_pos = s.base_center + com;
            m.fp.final_pos = m.fp.initial_pos;
            for (const auto& part : parts) {
                const auto& q = part.fp;
                const uint32_t base = static_cast<uint32_t>(m.fp.local_positions.size());
                for (const auto& p : q.local_positions) m.fp.local_positions.push_back(p + (q.initial_pos - m.fp.initial_pos));
                m.fp.local_normals.insert(m.fp.local_normals.end(), q.local_normals.begin(), q.local_normals.end());
                m.fp.local_uvs.insert(m.fp.local_uvs.end(), q.local_uvs.begin(), q.local_uvs.end());
                m.fp.local_colors.insert(m.fp.local_colors.end(), q.local_colors.begin(), q.local_colors.end());
                for (uint32_t i : q.local_indices) m.fp.local_indices.push_back(base + i);
                m.fp.tri_is_interior.insert(m.fp.tri_is_interior.end(), q.tri_is_interior.begin(), q.tri_is_interior.end());
            }
            made[j].push_back(std::move(m));
        }
    });
    for (auto& list : made) for (auto& m : list) push_piece(out, std::move(m.fp), std::move(m.poly), m.stats, si, m.can_split);

    // What is under the ground holds the building up; without foundations, whatever touches the ground does.
    auto extent = [&](const FracturePiece& p) {
        float lo = 0.0f, hi = 0.0f;
        for (const auto& h : p.convex_hull_points) { lo = std::min(lo, h.y); hi = std::max(hi, h.y); }
        return std::pair<float, float>{p.initial_pos.y - s.base_center.y + lo, p.initial_pos.y - s.base_center.y + hi};
    };
    bool any = false;
    for (std::size_t i = first; i < out.pieces.size(); ++i) {
        auto& p = out.pieces[i];
        if (p.structural_kind == StructuralKind::Furniture || p.structural_kind == StructuralKind::Glazing || p.structural_kind == StructuralKind::Partition) continue;
        const auto [lo, hi] = extent(p);
        p.is_static_anchor = lo < -0.3f || (p.structural_kind == StructuralKind::FloorSlab && lo <= 0.1f && hi <= 0.6f);
        any = any || p.is_static_anchor;
    }
    if (!any) {
        for (std::size_t i = first; i < out.pieces.size(); ++i) {
            if (extent(out.pieces[i]).first <= 0.45f && out.pieces[i].structural_kind != StructuralKind::Furniture) out.pieces[i].is_static_anchor = true;
        }
    }
    bond_pieces(out, first, s, cfg, 0.08f);
}

void add_mesh(Assembly& out, const PolyMesh& mesh, const FractureSettings& cfg, const std::vector<DestructionEvent>& events) {
    const Bounds3f b = mesh.compute_bounds();
    Structure s;
    s.base_center = {(b.min_pt.x + b.max_pt.x) * 0.5f, b.min_pt.y, (b.min_pt.z + b.max_pt.z) * 0.5f};
    s.size = {std::max(0.05f, b.max_pt.x - b.min_pt.x), std::max(0.05f, b.max_pt.y - b.min_pt.y), std::max(0.05f, b.max_pt.z - b.min_pt.z)};
    s.floor_height = s.size.y;
    const uint32_t si = static_cast<uint32_t>(out.structures.size());
    const std::size_t first = out.pieces.size();
    out.structures.push_back(s);
    const MaterialPalette pal = get_material_palette(cfg.material);
    const Vec3f half = s.size * 0.5f, mid = s.center();
    const DestructionEvent* e = nearest_event(events, mid);
    const Vec3f impact = e ? clamp_into(e->position - mid, half) : Vec3f{s.size.x * 0.28f, s.size.y * 0.08f, s.size.z * 0.44f};
    const SlabDef slab{half * -1.0f, half, cfg.material == "wood" ? wood_grain(half) : Vec3f{1, 1, 1}, static_cast<int>(cfg.target_pieces)};
    auto cells = compute_voronoi_cells_for_slab(slab.mn, slab.mx, generate_sites_for_slab(slab, cfg.material, impact, cfg.seed, 1u), slab.aniso);

    auto closed = closed_mesh_triangles(mesh, pal.exterior_col);
    for (auto& t : closed) for (auto& p : t.p) p = p - mid;
    struct Made { FracturePiece fp; ConvexPoly3D poly; PieceMeshStats stats; bool ok = false, failed = false; };
    std::vector<Made> made(cells.size());
    if (!closed.empty()) {
        parallel_for(0, cells.size(), 1, [&](std::size_t b0, std::size_t b1) {
            for (std::size_t k = b0; k < b1; ++k) {
                auto tris = closed;
                Made& m = made[k];
                if (!clip_closed_mesh(tris, cells[k])) { m.failed = true; continue; }
                double vol6 = 0.0;
                double cx = 0.0, cy = 0.0, cz = 0.0;
                LocalBox box;
                for (const auto& t : tris) {
                    const double v = static_cast<double>(dot3(t.p[0], cross3(t.p[1], t.p[2])));
                    vol6 += v;
                    const Vec3f sum = t.p[0] + t.p[1] + t.p[2];
                    cx += v * 0.25 * static_cast<double>(sum.x); cy += v * 0.25 * static_cast<double>(sum.y); cz += v * 0.25 * static_cast<double>(sum.z);
                    for (const auto& p : t.p) box.add(p);
                }
                const float vol = static_cast<float>(vol6 / 6.0);
                if (!(vol > 1e-7f)) continue;
                const Vec3f com{static_cast<float>(cx / vol6), static_cast<float>(cy / vol6), static_cast<float>(cz / vol6)};
                ConvexPoly3D solid = std::move(cells[k]);
                const float eps = std::max(1e-6f, 1e-6f * len3(half));
                clip_polyhedron_halfspace(solid, box.mn, {-1, 0, 0}, eps); clip_polyhedron_halfspace(solid, box.mx, {1, 0, 0}, eps);
                clip_polyhedron_halfspace(solid, box.mn, {0, -1, 0}, eps); clip_polyhedron_halfspace(solid, box.mx, {0, 1, 0}, eps);
                clip_polyhedron_halfspace(solid, box.mn, {0, 0, -1}, eps); clip_polyhedron_halfspace(solid, box.mx, {0, 0, 1}, eps);
                if (solid.empty()) solid = make_box_poly(box.mn, box.mx);
                translate_polyhedron(solid, com * -1.0f);
                Vec3f solid_com{};
                float solid_vol = 0.0f;
                FracturePiece& fp = m.fp;
                compute_poly_stats(solid, solid_com, fp.half_extents, solid_vol, fp.convex_hull_points);
                for (auto& h : fp.convex_hull_points) h = h + solid_com;
                fp.material = cfg.material;
                fp.mass_kg = std::max(0.5f, vol * pal.density_kg_m3);
                fp.initial_pos = mid + com;
                fp.final_pos = fp.initial_pos;
                for (const auto& t : tris) {
                    const Vec3f n = cross3(t.p[1] - t.p[0], t.p[2] - t.p[0]);
                    if (len3(n) < 1e-10f) continue; // Kept while cutting so the surface stays closed
                    const Vec3f nn = normalize(n);
                    const int ax = std::abs(nn.y) >= std::abs(nn.x) && std::abs(nn.y) >= std::abs(nn.z) ? 1 : (std::abs(nn.x) >= std::abs(nn.z) ? 0 : 2);
                    for (int v = 0; v < 3; ++v) {
                        const Vec3f p = t.p[static_cast<std::size_t>(v)];
                        fp.local_indices.push_back(static_cast<uint32_t>(fp.local_positions.size()));
                        fp.local_positions.push_back(p - com);
                        fp.local_normals.push_back(nn);
                        fp.local_uvs.push_back(ax == 1 ? Vec2f{p.x * 0.35f, p.z * 0.35f} : (ax == 0 ? Vec2f{p.z * 0.35f, p.y * 0.35f} : Vec2f{p.x * 0.35f, p.y * 0.35f}));
                        fp.local_colors.push_back(t.interior ? pal.interior_col : t.color[static_cast<std::size_t>(v)]);
                    }
                    fp.tri_is_interior.push_back(t.interior ? 1u : 0u);
                    m.stats.interior_tris += t.interior ? 1u : 0u;
                }
                m.poly = std::move(solid);
                m.ok = !fp.local_indices.empty();
            }
        });
    }
    const bool exact = !closed.empty() && std::none_of(made.begin(), made.end(), [](const Made& m) { return m.failed; });
    if (!exact) {
        cells = compute_voronoi_cells_for_slab(slab.mn, slab.mx, generate_sites_for_slab(slab, cfg.material, impact, cfg.seed, 1u), slab.aniso);
        made.assign(cells.size(), {});
        for (std::size_t k = 0; k < cells.size(); ++k) {
            made[k].fp.id = static_cast<uint32_t>(k);
            translate_polyhedron(cells[k], mid - s.base_center);
            made[k].ok = make_piece(std::move(cells[k]), {cfg.material, StructuralKind::ExteriorWall, si, 0u}, cfg, s.base_center, 0.5f,
                                    made[k].fp, made[k].poly, made[k].stats);
        }
    }
    out.volume = exact ? "exact_mesh_volume" : "axis_aligned_bounding_box_of_mesh";
    const float touch = std::min(0.45f, 0.05f * s.size.y);
    for (auto& m : made) {
        if (!m.ok) continue;
        float lowest = 0.0f;
        for (const auto& h : m.fp.convex_hull_points) lowest = std::min(lowest, h.y);
        m.fp.is_static_anchor = m.fp.initial_pos.y + lowest - s.base_center.y <= touch;
        push_piece(out, std::move(m.fp), std::move(m.poly), m.stats, si, !exact);
    }
    bond_pieces(out, first, s, cfg, std::min(0.22f, 0.02f * len3(s.size)));
}

} // namespace sx::ops::detail
