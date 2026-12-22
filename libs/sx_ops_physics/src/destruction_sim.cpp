#include "destruction_sim.hpp"

#include "sx/core/hash.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <utility>

namespace sx::ops::detail {

namespace {

constexpr float kGravity = 9.81f;
constexpr float kWaterDensity = 1000.0f;

float material_bond_per_m2(const std::string& mat) {
    if (mat == "glass") return 4.0e4f;
    if (mat == "wood") return 4.0e5f;
    if (mat == "brick") return 2.5e5f;
    return 7.0e5f;
}

// Share of its strength a material loses once fully heated.
float fire_weakening(const std::string& mat) {
    if (mat == "wood") return 1.0f;
    if (mat == "glass") return 1.0f;
    if (mat == "brick") return 0.45f;
    return 0.75f;
}

bool is_continuous(const std::string& kind) { return kind == "earthquake" || kind == "fire" || kind == "flood"; }

class Simulation {
public:
    Simulation(Assembly a, std::vector<DestructionEvent> events, const Ground& ground, const SimulationSettings& cfg)
        : asm_(std::move(a)), events_(std::move(events)), ground_(ground), cfg_(cfg), scene_(std::make_shared<DestructionScene>()) {}

    SimulationReport run();

private:
    void setup();
    void apply_events(uint32_t f);
    void blast(uint32_t ei);
    void collapse(uint32_t ei);
    void shake(uint32_t ei, uint32_t f);
    void burn(uint32_t ei, uint32_t f);
    void flood(uint32_t ei, uint32_t f);
    void break_bond(uint32_t c);
    float capacity(uint32_t c) const;
    float carrying(uint32_t piece, uint32_t support, uint32_t c) const;
    void update_support(bool initial);
    void release_unsupported(uint32_t f);
    bool split(std::size_t i, uint32_t f);
    float event_time(uint32_t ei, uint32_t f) const { return static_cast<float>(f - 1u - events_[ei].start_frame) * scene_->dt; }
    float rand(std::size_t i, uint32_t salt) const { return hash_unit_f32(cfg_.seed, static_cast<uint32_t>(i), salt); }
    const Structure& structure(std::size_t i) const { return asm_.structures[asm_.structure_of[i]]; }

    Assembly asm_;
    std::vector<DestructionEvent> events_;
    const Ground& ground_;
    SimulationSettings cfg_;
    std::shared_ptr<DestructionScene> scene_;
    SimulationReport report_;
    std::unique_ptr<RigidWorld> world_;

    std::vector<uint8_t> supported_;
    std::vector<Vec3f> pos_, rot_, vel_, prev_vel_;
    std::vector<std::vector<SimFrameTransform>> traj_;
    std::vector<float> heat_;
    std::vector<uint32_t> level_;            // Bonds between a piece and the foundation
    std::vector<float> load_n_;              // Weight carried by a piece, its own included
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> bonds_; // Per piece: neighbour, constraint
    std::vector<float> strength_;            // Per constraint, undamaged load capacity
    std::vector<uint32_t> blast_of_;         // Per piece, event that cut it off (this frame)
    std::vector<Vec3f> sway_;                // Displacement of a piece at the moment it was released
    std::vector<uint32_t> released_at_;
    bool changed_ = false;
};

void Simulation::break_bond(uint32_t ci) {
    auto& c = scene_->constraints[ci];
    if (c.broken) return;
    c.broken = true;
    changed_ = true;
    if (scene_->debris_positions.size() >= 600u * asm_.structures.size()) return;
    const Vec3f mid = (pos_[c.piece_a] + pos_[c.piece_b]) * 0.5f;
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t salt = (c.piece_a * 65537u + c.piece_b) * 2u + k;
        const float x = mid.x + (hash_unit_f32(cfg_.seed, salt, 61u) - 0.5f) * 1.5f, z = mid.z + (hash_unit_f32(cfg_.seed, salt, 62u) - 0.5f) * 1.5f;
        scene_->debris_positions.push_back({x, ground_.sample(x, z) + 0.10f, z});
    }
}

float Simulation::capacity(uint32_t ci) const {
    const auto& c = scene_->constraints[ci];
    if (heat_.empty()) return strength_[ci];
    const auto left = [&](uint32_t p) {
        return std::max(0.02f, 1.0f - std::min(1.0f, heat_[p]) * fire_weakening(scene_->pieces[p].material));
    };
    return strength_[ci] * std::min(left(c.piece_a), left(c.piece_b));
}

// Weight that `support` can take from `piece`: a joint resists compression far better than shear, and shear better than
// the traction of a piece hanging from it.
float Simulation::carrying(uint32_t piece, uint32_t support, uint32_t ci) const {
    const auto &p = scene_->pieces[piece], &q = scene_->pieces[support];
    const float dy = p.initial_pos.y - q.initial_pos.y, reach = 0.7f * (p.half_extents.y + q.half_extents.y);
    return capacity(ci) * (dy >= reach ? 1.0f : (dy > -reach ? 0.25f : 0.1f));
}

// Finds what still stands on the foundation and how much weight each piece passes down. Loads follow the shortest
// chains of bonds; a piece whose load exceeds what the bonds below it can carry loses them.
void Simulation::update_support(bool initial) {
    const std::size_t n = scene_->pieces.size();
    constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
    level_.assign(n, kNone);
    load_n_.assign(n, 0.0f);
    std::vector<uint32_t> order;
    for (std::size_t i = 0; i < bonds_.size(); ++i) {
        if (scene_->pieces[i].is_static_anchor) { level_[i] = 0; order.push_back(static_cast<uint32_t>(i)); }
    }
    for (std::size_t k = 0; k < order.size(); ++k) {
        const uint32_t u = order[k];
        for (const auto& [v, c] : bonds_[u]) {
            if (level_[v] != kNone || scene_->constraints[c].broken || (!initial && !supported_[v])) continue;
            level_[v] = level_[u] + 1u;
            order.push_back(v);
        }
    }
    for (uint32_t i : order) load_n_[i] = scene_->pieces[i].mass_kg * kGravity;
    for (std::size_t k = order.size(); k-- > 0;) {
        const uint32_t u = order[k];
        if (level_[u] == 0) continue;
        float total = 0.0f;
        for (const auto& [v, c] : bonds_[u]) if (!scene_->constraints[c].broken && level_[v] + 1u == level_[u]) total += carrying(u, v, c);
        if (total <= 0.0f) continue;
        if (initial) {
            // The undamaged structure stands with a margin, whatever the size of its joints.
            const float need = load_n_[u] * cfg_.safety_factor;
            if (total < need) {
                for (const auto& [v, c] : bonds_[u]) if (level_[v] + 1u == level_[u]) strength_[c] *= need / total;
                total = need;
            }
        } else if (cfg_.progressive_collapse && load_n_[u] > total) {
            for (const auto& [v, c] : bonds_[u]) if (level_[v] + 1u == level_[u]) break_bond(c);
            continue;
        }
        for (const auto& [v, c] : bonds_[u]) {
            if (!scene_->constraints[c].broken && level_[v] + 1u == level_[u]) load_n_[v] += load_n_[u] * (carrying(u, v, c) / total);
        }
    }
}

void Simulation::setup() {
    const std::size_t n = asm_.pieces.size();
    scene_->sim_frames = cfg_.frames;
    scene_->dt = 1.0f / 60.0f;
    scene_->pieces = std::move(asm_.pieces);
    scene_->constraints = std::move(asm_.constraints);
    scene_->events = events_;
    for (const auto& s : asm_.mesh_stats) {
        scene_->interior_cut_triangles += s.interior_tris;
        scene_->rebar_bar_count += s.rebar_bars;
    }
    pos_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        pos_[i] = scene_->pieces[i].initial_pos;
        // The soil holds whatever is mostly buried (foundations, storeys dug into a slope).
        if (pos_[i].y < ground_.sample(pos_[i].x, pos_[i].z) - 0.05f) scene_->pieces[i].is_static_anchor = true;
    }
    rot_.assign(n, {});
    vel_.assign(n, {});
    prev_vel_.assign(n, {});
    sway_.assign(n, {});
    released_at_.assign(n, 0u);
    blast_of_.assign(n, ~0u);
    supported_.assign(n, 1u);
    bonds_.resize(n);
    strength_.resize(scene_->constraints.size());
    for (std::size_t c = 0; c < scene_->constraints.size(); ++c) {
        const auto& k = scene_->constraints[c];
        bonds_[k.piece_a].push_back({k.piece_b, static_cast<uint32_t>(c)});
        bonds_[k.piece_b].push_back({k.piece_a, static_cast<uint32_t>(c)});
        const auto &a = scene_->pieces[k.piece_a], &b = scene_->pieces[k.piece_b];
        strength_[c] = std::max(k.strength_newtons, asm_.contact_area_m2[c] * std::min(material_bond_per_m2(a.material), material_bond_per_m2(b.material)));
    }
    for (const auto& e : events_) if (e.kind == "fire") heat_.assign(n, 0.0f);
    update_support(true);

    float min_x = 1e9f, max_x = -1e9f, min_z = 1e9f, max_z = -1e9f, height = 0.0f;
    for (const auto& s : asm_.structures) {
        const float r = 0.5f * std::sqrt(s.size.x * s.size.x + s.size.z * s.size.z);
        min_x = std::min(min_x, s.base_center.x - r); max_x = std::max(max_x, s.base_center.x + r);
        min_z = std::min(min_z, s.base_center.z - r); max_z = std::max(max_z, s.base_center.z + r);
        height = std::max(height, s.size.y);
    }
    world_ = std::make_unique<RigidWorld>(ground_, min_x, max_x, min_z, max_z, 40.0f + 2.0f * height);
    traj_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        (void)world_->add({&asm_.polys[i], scene_->pieces[i].half_extents, scene_->pieces[i].mass_kg}, pos_[i], false);
        traj_[i].reserve(cfg_.frames);
        traj_[i].push_back({pos_[i], {}});
    }
    scene_->used_cyphys = RigidWorld::has_contacts();
}

void Simulation::blast(uint32_t ei) {
    const auto& e = events_[ei];
    const float r = std::max(0.1f, e.radius_m);
    for (std::size_t c = 0; c < scene_->constraints.size(); ++c) {
        auto& k = scene_->constraints[c];
        if (k.broken) continue;
        const float dist = len3((pos_[k.piece_a] + pos_[k.piece_b]) * 0.5f - e.position);
        if (dist >= r) continue;
        const float falloff = 1.0f - dist / r;
        if (e.magnitude * falloff * falloff > k.strength_newtons) break_bond(static_cast<uint32_t>(c));
    }
    const float dir_len = len3(e.direction);
    for (std::size_t i = 0; i < scene_->pieces.size(); ++i) {
        blast_of_[i] = ei;
        if (supported_[i]) continue;
        // Pieces already loose are pushed again.
        const Vec3f d = pos_[i] - e.position;
        const float dist = std::max(0.4f, len3(d));
        if (dist >= r) continue;
        const float dv = std::min(16.5f, e.magnitude * (1.0f - dist / r) / std::max(90.0f, scene_->pieces[i].mass_kg * 11.0f));
        vel_[i] = vel_[i] + (dir_len > 1e-4f ? e.direction * (dv / dir_len) : d * (dv / dist));
        prev_vel_[i] = vel_[i];
        world_->set_velocity(i, vel_[i]);
    }
}

// Controlled demolition: the storey at the height of the event loses its bearing elements inside the radius.
void Simulation::collapse(uint32_t ei) {
    const auto& e = events_[ei];
    for (std::size_t i = 0; i < bonds_.size(); ++i) {
        const auto& p = scene_->pieces[i];
        if (!supported_[i] || p.is_static_anchor) continue;
        if (p.structural_kind == StructuralKind::FloorSlab || p.structural_kind == StructuralKind::RoofSlab) continue;
        const Vec3f d = pos_[i] - e.position;
        const float storey = structure(i).floor_height;
        if (std::sqrt(d.x * d.x + d.z * d.z) > e.radius_m || std::abs(d.y) > 0.6f * storey + p.half_extents.y) continue;
        for (const auto& [v, c] : bonds_[i]) break_bond(c);
        blast_of_[i] = ei;
    }
}

void Simulation::shake(uint32_t ei, uint32_t f) {
    const auto& e = events_[ei];
    const float t = event_time(ei, f), duration = static_cast<float>(cfg_.frames - 1u - e.start_frame) * scene_->dt;
    if (f % 2u != 0u || duration <= 0.0f) return;
    const float envelope = std::sin(3.14159265f * std::clamp(t / duration, 0.0f, 1.0f));
    const float accel = e.magnitude * envelope;
    for (std::size_t i = 0; i < bonds_.size(); ++i) {
        if (!supported_[i] || scene_->pieces[i].is_static_anchor || level_[i] == ~0u) continue;
        const Structure& s = structure(i);
        const float up = std::clamp((pos_[i].y - s.base_center.y) / s.size.y, 0.0f, 1.0f);
        // Lateral force of the carried weight, amplified with height, against a third of the vertical strength.
        const float demand = load_n_[i] * accel * (0.8f + 1.2f * up) * (0.6f + 0.8f * rand(i, 91u));
        float hold = 0.0f;
        for (const auto& [v, c] : bonds_[i]) if (!scene_->constraints[c].broken && level_[v] < level_[i]) hold += capacity(c);
        if (demand <= 0.33f * hold) continue;
        for (const auto& [v, c] : bonds_[i]) if (level_[v] < level_[i]) break_bond(c);
        blast_of_[i] = ei;
    }
}

void Simulation::burn(uint32_t ei, uint32_t f) {
    const auto& e = events_[ei];
    const float front = std::min(e.radius_m, 1.0f + cfg_.fire_spread_mps * event_time(ei, f));
    for (std::size_t i = 0; i < heat_.size() && i < bonds_.size(); ++i) {
        if (heat_[i] >= 1.0f) continue;
        Vec3f d = pos_[i] - e.position;
        if (d.y > 0.0f) d.y *= 0.6f; // Fire climbs faster than it spreads
        else d.y *= 1.8f;
        const float inside = front - len3(d);
        if (inside <= 0.0f) continue;
        const float before = heat_[i];
        const auto& mat = scene_->pieces[i].material;
        const float rate = mat == "wood" ? 0.55f : (mat == "glass" ? 0.9f : 0.28f);
        heat_[i] = std::min(1.0f, heat_[i] + rate * e.magnitude * scene_->dt * std::min(1.0f, 0.4f + inside * 0.2f));
        if (mat == "glass" && heat_[i] > 0.35f && before <= 0.35f && supported_[i]) for (const auto& [v, c] : bonds_[i]) break_bond(c);
        if (before < 1.0f && f % 6u == 0u) changed_ = true; // Weaker bonds: loads must be checked again
    }
}

void Simulation::flood(uint32_t ei, uint32_t f) {
    const auto& e = events_[ei];
    const float rise = std::clamp(event_time(ei, f) / 1.5f, 0.0f, 1.0f);
    for (std::size_t i = 0; i < scene_->pieces.size(); ++i) {
        auto& p = scene_->pieces[i];
        const Structure& s = structure(i);
        const float dx = pos_[i].x - e.position.x, dz = pos_[i].z - e.position.z;
        if (std::sqrt(dx * dx + dz * dz) > e.radius_m) continue;
        const float surface = s.base_center.y + e.magnitude * rise;
        const float he = p.half_extents.y;
        const float wet = std::clamp((surface - (pos_[i].y - he)) / (2.0f * he), 0.0f, 1.0f);
        if (wet <= 0.0f) continue;
        Vec3f flow = e.direction;
        flow.y = 0.0f;
        if (len3(flow) < 1e-4f) { flow = s.base_center - e.position; flow.y = 0.0f; }
        flow = len3(flow) < 1e-3f ? Vec3f{1, 0, 0} : normalize(flow);
        const float speed = std::sqrt(kGravity * e.magnitude) * rise;
        if (supported_[i]) {
            if (p.is_static_anchor || f % 3u != 0u || i >= bonds_.size()) continue;
            const float area = 4.0f * he * std::max(p.half_extents.x, p.half_extents.z) * wet;
            const float push = 0.75f * kWaterDensity * speed * speed * area;
            float hold = 0.0f;
            for (const auto& [v, c] : bonds_[i]) if (!scene_->constraints[c].broken) hold += capacity(c);
            if (push <= 0.12f * hold * (0.7f + 0.6f * rand(i, 95u))) continue;
            for (const auto& [v, c] : bonds_[i]) break_bond(c);
            blast_of_[i] = ei;
        } else {
            const float density = get_material_palette(p.material).density_kg_m3;
            const float drag = std::min(1.0f, 2.2f * scene_->dt * kWaterDensity / density) * wet;
            Vec3f v = vel_[i];
            v.y += kGravity * scene_->dt * wet * std::min(1.6f, kWaterDensity / density);
            v = v + Vec3f{(flow.x * speed * 0.6f - v.x) * drag, -v.y * drag, (flow.z * speed * 0.6f - v.z) * drag};
            vel_[i] = v;
            prev_vel_[i] = v;
            world_->set_velocity(i, v);
        }
    }
}

void Simulation::apply_events(uint32_t f) {
    for (uint32_t ei = 0; ei < events_.size(); ++ei) {
        const auto& e = events_[ei];
        if (f < e.start_frame + 1u) continue;
        const bool now = f == e.start_frame + 1u;
        if (now && (e.kind == "blast" || e.kind == "impact")) blast(ei);
        else if (now && e.kind == "collapse") collapse(ei);
        else if (e.kind == "earthquake") shake(ei, f);
        else if (e.kind == "fire") burn(ei, f);
        else if (e.kind == "flood") flood(ei, f);
    }
}

void Simulation::release_unsupported(uint32_t f) {
    const std::size_t n = bonds_.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (!supported_[i] || level_[i] != ~0u) continue;
        supported_[i] = 0u;
        released_at_[i] = f;
        auto& p = scene_->pieces[i];
        p.dynamic_release_frame = f > 1u ? static_cast<int32_t>(f) : 0;
        Vec3f v{}, spin{};
        const uint32_t ei = blast_of_[i];
        const auto calm = [&](uint32_t salt) { return rand(i, salt) - 0.5f; };
        if (ei != ~0u && !is_continuous(events_[ei].kind) && events_[ei].kind != "collapse") {
            const auto& e = events_[ei];
            const Vec3f d = pos_[i] - e.position;
            const float dist = std::max(0.4f, len3(d));
            const float falloff = std::clamp(1.0f - dist / (std::max(0.1f, e.radius_m) * 1.35f), 0.0f, 1.0f);
            const float dv = std::min(16.5f, e.magnitude * falloff / std::max(90.0f, p.mass_kg * 11.0f));
            const float dir_len = len3(e.direction);
            v = dir_len > 1e-4f ? e.direction * (dv / dir_len) : d * (dv / dist);
            v.y += 1.8f * falloff;
            const float w = 4.2f * std::max(0.1f, falloff);
            spin = {calm(21u) * w, calm(22u) * w, calm(23u) * w};
            ++report_.released_by_blast;
        } else {
            v = {calm(24u) * 0.4f, 0.0f, calm(25u) * 0.4f};
            spin = {calm(21u) * 0.5f, calm(22u) * 0.5f, calm(23u) * 0.5f};
            if (ei == ~0u) ++report_.released_by_overload;
        }
        p.event_index = ei == ~0u ? 0u : ei;
        vel_[i] = v;
        prev_vel_[i] = v;
        sway_[i] = traj_[i].back().pos - pos_[i];
        world_->release(i, p.mass_kg, v, spin);
    }
}

// Splits a loose piece in two. The parent keeps the half behind the cut plane, the half in front becomes a new piece,
// appended last. Both get their own pivot (their centre of mass) and every recorded frame is re-expressed for it, so
// before the split the two halves coincide exactly with the whole piece. Returns false, changing nothing, when the cut
// is degenerate.
bool Simulation::split(std::size_t i, uint32_t f) {
    const uint32_t salt = static_cast<uint32_t>(i) * 4099u + f * 17u;
    const Vec3f cut_n = normalize({hash_unit_f32(cfg_.seed, salt, 71u) - 0.5f, (hash_unit_f32(cfg_.seed, salt, 72u) - 0.5f) * 0.6f,
                                   hash_unit_f32(cfg_.seed, salt, 73u) - 0.5f});
    HalfPoly ha, hb;
    if (!split_poly_through_origin(asm_.polys[i], cut_n, ha, hb)) return false;
    const std::string mat = scene_->pieces[i].material;
    MaterialPalette pal = get_material_palette(mat);
    if (scene_->pieces[i].exterior_color.x >= 0.0f) pal.exterior_col = scene_->pieces[i].exterior_color;
    const bool rebar = cfg_.rebar && mat == "concrete";
    const Vec3f rest = scene_->pieces[i].initial_pos, sample = rest - structure(i).base_center;
    const Vec3f p0 = pos_[i], r0 = rot_[i], v0 = vel_[i];
    const float mass = scene_->pieces[i].mass_kg, frac = ha.vol / (ha.vol + hb.vol);
    const float ma = mass * frac, mb = mass - ma;
    const auto noise = [&](const Vec3f& he) { return std::min(resolve_interior_noise(cfg_.interior_noise_m, pal), 0.4f * std::min({he.x, he.y, he.z})); };

    FracturePiece child = scene_->pieces[i];
    child.id = static_cast<uint32_t>(scene_->pieces.size());
    child.half_extents = hb.he;
    child.mass_kg = mb;
    child.is_static_anchor = false;
    child.initial_pos = rest + hb.com;
    child.final_pos = child.initial_pos;
    child.convex_hull_points = std::move(hb.hull);
    child.fracture_level = 2;
    child.dynamic_release_frame = static_cast<int32_t>(f);
    const PieceMeshStats child_stats = build_piece_mesh_from_poly(hb.poly, sample + hb.com, pal, noise(hb.he), rebar, cfg_.seed + f + 7u, child);

    FracturePiece& parent = scene_->pieces[i];
    scene_->interior_cut_triangles -= asm_.mesh_stats[i].interior_tris;
    scene_->rebar_bar_count -= asm_.mesh_stats[i].rebar_bars;
    parent.fracture_level = 2;
    parent.half_extents = ha.he;
    parent.mass_kg = ma;
    parent.convex_hull_points = std::move(ha.hull);
    parent.initial_pos = rest + ha.com;
    asm_.mesh_stats[i] = build_piece_mesh_from_poly(ha.poly, sample + ha.com, pal, noise(ha.he), rebar, cfg_.seed + f, parent);
    scene_->interior_cut_triangles += asm_.mesh_stats[i].interior_tris + child_stats.interior_tris;
    scene_->rebar_bar_count += asm_.mesh_stats[i].rebar_bars + child_stats.rebar_bars;
    asm_.polys[i] = std::move(ha.poly);

    std::vector<SimFrameTransform> child_traj = traj_[i];
    for (auto& t : child_traj) t.pos = t.pos + rotate_euler_xyz(hb.com, t.rot_rad);
    for (auto& t : traj_[i]) t.pos = t.pos + rotate_euler_xyz(ha.com, t.rot_rad);

    // Same orientation and spin, a small momentum-conserving push apart.
    const Vec3f push = rotate_euler_xyz(cut_n, r0) * (1.2f / (ma + mb));
    pos_[i] = p0 + rotate_euler_xyz(ha.com, r0);
    vel_[i] = v0 - push * mb;
    prev_vel_[i] = vel_[i];
    const Vec3f child_pos = p0 + rotate_euler_xyz(hb.com, r0), child_vel = v0 + push * ma;

    const std::size_t body = world_->split(i, {&asm_.polys[i], parent.half_extents, ma}, pos_[i], vel_[i], {&hb.poly, hb.he, mb}, child_pos, child_vel);
    (void)body; // Bodies and pieces are appended together: same index
    asm_.polys.push_back(std::move(hb.poly));
    asm_.can_split.push_back(0u);
    asm_.can_split[i] = 0u;
    asm_.mesh_stats.push_back(child_stats);
    asm_.structure_of.push_back(asm_.structure_of[i]);
    scene_->pieces.push_back(std::move(child));
    supported_.push_back(0u);
    pos_.push_back(child_pos);
    rot_.push_back(r0);
    vel_.push_back(child_vel);
    prev_vel_.push_back(child_vel);
    sway_.push_back(sway_[i]);
    released_at_.push_back(released_at_[i]);
    blast_of_.push_back(blast_of_[i]);
    if (!heat_.empty()) heat_.push_back(heat_[i]);
    traj_.push_back(std::move(child_traj));
    for (int k = 0; k < 2; ++k) {
        const float x = p0.x + (hash_unit_f32(cfg_.seed, salt + static_cast<uint32_t>(k), 81u) - 0.5f) * 1.4f;
        const float z = p0.z + (hash_unit_f32(cfg_.seed, salt + static_cast<uint32_t>(k), 82u) - 0.5f) * 1.4f;
        scene_->debris_positions.push_back({x, ground_.sample(x, z) + 0.08f, z});
    }
    ++scene_->impact_refracture_events;
    return true;
}

SimulationReport Simulation::run() {
    setup();
    for (uint32_t f = 1; f < cfg_.frames; ++f) {
        std::fill(blast_of_.begin(), blast_of_.end(), ~0u);
        // Bonds broken by the last load check move their load to the neighbours a few frames later, so a collapse
        // progresses through the building instead of happening at once.
        const bool pending = changed_;
        changed_ = false;
        apply_events(f);
        if (changed_ || (pending && f % 3u == 0u)) {
            changed_ = false;
            update_support(false);
            release_unsupported(f);
        } else {
            changed_ = pending;
        }
        world_->step(scene_->dt);

        Vec3f shake{};
        for (const auto& e : events_) {
            if (e.kind != "earthquake" || f <= e.start_frame) continue;
            const float t = static_cast<float>(f - 1u - e.start_frame) * scene_->dt, dur = std::max(scene_->dt, static_cast<float>(cfg_.frames - 1u - e.start_frame) * scene_->dt);
            const float amp = std::min(0.25f, 0.14f * e.magnitude) * std::sin(3.14159265f * std::clamp(t / dur, 0.0f, 1.0f));
            shake.x += amp * (std::sin(t * 11.3f) + 0.5f * std::sin(t * 23.9f + 1.0f)) / 1.5f;
            shake.z += amp * (std::sin(t * 9.1f + 0.7f) + 0.5f * std::sin(t * 19.7f)) / 1.5f;
        }
        std::vector<std::size_t> to_split;
        const std::size_t n = scene_->pieces.size();
        for (std::size_t i = 0; i < n; ++i) {
            if (supported_[i]) {
                const Structure& s = structure(i);
                const float up = std::clamp((pos_[i].y - s.base_center.y) / s.size.y, 0.0f, 1.0f);
                traj_[i].push_back({scene_->pieces[i].is_static_anchor ? pos_[i] : pos_[i] + shake * up, {}});
                continue;
            }
            RigidState st = world_->state(i);
            const float ground = ground_.sample(st.pos.x, st.pos.z);
            if (st.pos.y < ground - 0.05f) {
                // Pushed through the terrain surface by the pieces above it.
                st.pos.y = ground + 0.5f * std::min({scene_->pieces[i].half_extents.x, scene_->pieces[i].half_extents.y, scene_->pieces[i].half_extents.z});
                st.vel = {st.vel.x * 0.5f, 0.0f, st.vel.z * 0.5f};
                world_->place(i, st.pos, st.vel);
            }
            pos_[i] = st.pos;
            rot_[i] = st.rot;
            vel_[i] = st.vel;
            const float shock = len3(vel_[i] - prev_vel_[i]);
            prev_vel_[i] = vel_[i];
            if (cfg_.refracture && f >= released_at_[i] + 3u && asm_.can_split[i] && scene_->pieces[i].mass_kg > 40.0f && shock >= cfg_.refracture_dv) {
                if (scene_->impact_refracture_events + to_split.size() < cfg_.max_refractures) to_split.push_back(i);
                else ++report_.refractures_refused;
            }
            const float fade = std::max(0.0f, 1.0f - static_cast<float>(f - released_at_[i]) / 12.0f);
            traj_[i].push_back({pos_[i] + sway_[i] * fade, rot_[i]});
        }
        for (std::size_t i : to_split) (void)split(i, f);
    }

    const std::size_t n = scene_->pieces.size();
    scene_->frame_transforms.resize(static_cast<std::size_t>(cfg_.frames) * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (uint32_t f = 0; f < cfg_.frames; ++f) scene_->frame_transforms[static_cast<std::size_t>(f) * n + i] = traj_[i][f];
        auto& p = scene_->pieces[i];
        p.final_pos = pos_[i];
        p.final_rot_rad = rot_[i];
        p.final_velocity = supported_[i] ? Vec3f{} : vel_[i];
        p.is_sleeping = supported_[i] || dot3(vel_[i], vel_[i]) < 0.05f;
        if (!heat_.empty() && heat_[i] > 0.0f) {
            p.char_amount = heat_[i];
            ++report_.burnt_pieces;
            const Vec3f soot{0.05f, 0.045f, 0.04f};
            const float k = 0.9f * heat_[i];
            for (auto& c : p.local_colors) c = c * (1.0f - k) + soot * k;
        }
    }
    report_.scene = std::move(scene_);
    return std::move(report_);
}

} // namespace

SimulationReport simulate(Assembly assembly, std::vector<DestructionEvent> events, const Ground& ground, const SimulationSettings& cfg) {
    return Simulation(std::move(assembly), std::move(events), ground, cfg).run();
}

std::shared_ptr<PolyMesh> bake_ruins(const DestructionScene& scene, uint32_t seed, const std::string& material_name) {
    auto pos = std::make_shared<std::vector<Vec3f>>(), nrm = std::make_shared<std::vector<Vec3f>>(), col = std::make_shared<std::vector<Vec3f>>();
    auto uvs = std::make_shared<std::vector<Vec2f>>();
    auto idx = std::make_shared<std::vector<uint32_t>>();
    std::size_t verts = 0, indices = 0;
    for (const auto& p : scene.pieces) { verts += p.local_positions.size(); indices += p.local_indices.size(); }
    pos->reserve(verts); nrm->reserve(verts); col->reserve(verts); uvs->reserve(verts); idx->reserve(indices);
    for (const auto& p : scene.pieces) append_fracture_piece_world(p, p.final_pos, p.final_rot_rad, *pos, *nrm, *uvs, *col, *idx);
    const Vec3f rubble = get_material_palette(scene.pieces.empty() ? "concrete" : scene.pieces[0].material).interior_col * 0.92f;
    for (std::size_t d = 0; d < scene.debris_positions.size(); ++d) {
        const uint32_t di = static_cast<uint32_t>(d);
        const float r = 0.14f + 0.22f * hash_unit_f32(seed, di, 41u);
        append_rubble_shard(*pos, *nrm, *uvs, *col, *idx, scene.debris_positions[d],
                            {0.4f * hash_unit_f32(seed, di, 42u), static_cast<float>(d) * 0.9f, 0.25f}, {r, r * 0.65f, r * 0.85f}, rubble);
    }
    auto mesh = std::make_shared<PolyMesh>();
    mesh->positions = pos; mesh->normals = nrm; mesh->uvs = uvs; mesh->colors = col; mesh->indices = idx;
    mesh->material_name = material_name;
    return mesh;
}

std::shared_ptr<const PolyMesh> merge_meshes(const std::shared_ptr<const PolyMesh>& a, const std::shared_ptr<const PolyMesh>& b) {
    if (!a || !a->positions || !a->indices || a->indices->empty()) return b;
    const std::size_t na = a->positions->size();
    auto join = [&](const auto& ca, const auto& cb, auto fill) {
        using V = std::vector<decltype(fill)>;
        auto v = std::make_shared<V>();
        v->reserve(na + b->positions->size());
        if (ca && ca->size() == na) v->assign(ca->begin(), ca->end()); else v->assign(na, fill);
        if (cb && cb->size() == b->positions->size()) v->insert(v->end(), cb->begin(), cb->end()); else v->resize(na + b->positions->size(), fill);
        return v;
    };
    auto out = std::make_shared<PolyMesh>(*b);
    out->positions = join(a->positions, b->positions, Vec3f{});
    out->normals = join(a->normals, b->normals, Vec3f{0.0f, 1.0f, 0.0f});
    out->uvs = join(a->uvs, b->uvs, Vec2f{});
    out->colors = join(a->colors, b->colors, Vec3f{0.72f, 0.70f, 0.66f});
    auto idx = std::make_shared<std::vector<uint32_t>>(*a->indices);
    for (uint32_t i : *b->indices) idx->push_back(static_cast<uint32_t>(na) + i);
    out->indices = std::move(idx);
    // The renderers skip their own buildings when the mesh already holds the city.
    if (a->material_name == "SeedxelCity" || a->material_name.starts_with("SeedxelModularKit_")) out->material_name = a->material_name;
    return out;
}

} // namespace sx::ops::detail
