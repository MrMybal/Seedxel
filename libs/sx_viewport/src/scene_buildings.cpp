#include "viewport_internal.hpp"
#include "sx/core/building_geometry.hpp"
#include "sx/core/hash.hpp"

#include <algorithm>
#include <cmath>

namespace sx::viewport::detail {

namespace {

constexpr float kPaving = 2.0f, kMasonry = 3.0f, kGlass = 4.0f, kRoof = 5.0f, kWarmLight = 9.0f, kAccentLight = 12.0f;

// Free rectangle of a flat roof, in the building frame.
struct RoofSpot {
    Vec3f center{};
    float width = 0.0f, depth = 0.0f;
};

RoofSpot roof_spot(const BuildingTier& tier) {
    RoofSpot spot;
    if (!tier.parts.empty()) {
        const LocalRect& r = tier.parts.front();
        spot.center = {(r.min_x + r.max_x) * 0.5f, 0.0f, (r.min_z + r.max_z) * 0.5f};
        spot.width = r.max_x - r.min_x;
        spot.depth = r.max_z - r.min_z;
        return spot;
    }
    const auto& o = tier.outline;
    for (const auto& p : o) spot.center = spot.center + p * (1.0f / static_cast<float>(o.size()));
    if (!point_in_poly_xz(spot.center.x, spot.center.z, o)) return spot;
    float reach = 1e9f;
    for (std::size_t i = 0; i < o.size(); ++i) {
        const Vec3f &a = o[i], &b = o[(i + 1) % o.size()];
        const float ex = b.x - a.x, ez = b.z - a.z;
        const float t = std::clamp(((spot.center.x - a.x) * ex + (spot.center.z - a.z) * ez) / std::max(1e-6f, ex * ex + ez * ez), 0.0f, 1.0f);
        reach = std::min(reach, std::hypot(spot.center.x - a.x - ex * t, spot.center.z - a.z - ez * t));
    }
    spot.width = spot.depth = reach * 1.41f;
    return spot;
}

class ShellBuilder {
public:
    ShellBuilder(SceneMesh& scene, const BuildingSpec& building)
        : scene_(scene), b_(building), tiers_(building_tiers(building)), floors_(std::max(1u, building.floors)),
          height_(static_cast<float>(floors_) * building.floor_height_m), wall_(building_wall_color(building)) {}

    void build() {
        for (const auto& tier : tiers_) {
            if (tier.outline.size() < 3) return;
        }
        foundation();
        walls();
        solids();
        street_front();
        if (b_.is_landmark) landmark_crown();
        else rooftop();
    }

private:
    void box(const Vec3f& local, float w, float h, float d, const Vec3f& color, float mat) {
        const Vec3f at = b_.local_to_world(local);
        append_arch_box(scene_.verts, scene_.inds, at, b_.yaw_rad, w, h, d, color, mat, mat);
        scene_.bounds.expand({at.x, at.y + h * 0.5f, at.z});
    }

    void ledge(const std::vector<Vec3f>& outline, float out, float y0, float y1, const Vec3f& color, float mat) {
        const auto ring = offset_polygon_xz(outline, -out);
        if (ring.empty()) return;
        append_outline_walls(scene_, b_, ring, y0, y1, color, mat);
        append_outline_cap(scene_, b_, ring, y1, color, mat);
    }

    void foundation() {
        const float drop = std::max(6.5f, b_.foundation_depth_m);
        ledge(tiers_.front().outline, 0.25f, -drop, 0.35f, {0.52f, 0.51f, 0.49f}, kPaving);
    }

    bool glazed() const { return b_.is_landmark || b_.facade_material == "glass"; }

    void walls() {
        const float storey = b_.floor_height_m;
        for (std::size_t i = 0; i < tiers_.size(); ++i) {
            const auto& tier = tiers_[i];
            float y0 = static_cast<float>(tier.first_floor) * storey;
            const float y1 = i + 1 < tiers_.size() ? static_cast<float>(tiers_[i + 1].first_floor) * storey : height_;
            if (i == 0 && glazed() && floors_ > 2u) {
                const float podium = std::min(storey * 2.0f, y1);
                append_outline_walls(scene_, b_, tier.outline, y0, podium, {0.36f, 0.38f, 0.42f}, kMasonry);
                y0 = podium;
            }
            append_outline_walls(scene_, b_, tier.outline, y0, y1, wall_, glazed() ? kGlass : kMasonry);
            append_outline_cap(scene_, b_, tier.outline, y1, {0.34f, 0.35f, 0.37f}, kRoof);
        }
        if (b_.zone == BuildingZone::Historic || (b_.zone == BuildingZone::Commercial && !glazed())) {
            ledge(tiers_.back().outline, 0.35f, height_ - 0.40f, height_ + 0.05f, {0.77f, 0.73f, 0.67f}, kPaving);
        }
    }

    // Roofs, parapets, balconies, pilasters and turrets are the solids of every other consumer of the building.
    void solids() {
        BuildingSpec shell;
        shell.id = b_.id;
        shell.zone = b_.zone;
        shell.shape = b_.shape;
        shell.roof_style = b_.roof_style;
        shell.center = b_.center;
        shell.yaw_rad = b_.yaw_rad;
        shell.width_m = b_.width_m;
        shell.depth_m = b_.depth_m;
        shell.floors = floors_;
        shell.floor_height_m = b_.floor_height_m;
        shell.foundation_depth_m = 0.0f;
        shell.facade_material = b_.facade_material;
        shell.tiers = tiers_;
        bool roof = false;
        for (const auto& p : b_.placements) {
            const bool is_roof = p.piece_id.starts_with("roof_");
            if (!is_roof && p.piece_id != "balcony_slab" && p.piece_id != "pilaster" && p.piece_id != "corner_turret") continue;
            roof = roof || (is_roof && p.piece_id != "roof_dormer");
            shell.placements.push_back(p);
        }
        if (!roof) {
            ModularPlacement p;
            p.piece_id = "roof_slab";
            p.world_pos = b_.local_to_world({0.0f, height_, 0.0f});
            p.yaw_rad = b_.yaw_rad;
            p.building_id = b_.id;
            p.floor_index = floors_;
            shell.placements.push_back(p);
        }
        BuildingSolidOptions options;
        options.interiors = options.furniture = options.pierce_openings = false;
        SolidMesh solid;
        visit_building_solids(shell, options, [&](const StructuralElement& e, const Vec3f& color) {
            solid.positions.clear();
            solid.normals.clear();
            solid.uvs.clear();
            solid.colors.clear();
            solid.indices.clear();
            const bool wall = e.kind == StructuralKind::ExteriorWall;
            append_structural_element(solid, e, wall ? wall_ : color);
            const float mat = e.kind == StructuralKind::RoofSlab ? kRoof : e.kind == StructuralKind::Glazing ? kGlass
                            : wall && e.floor_index < floors_ ? kMasonry : kObjectMaterial;
            const auto base = static_cast<uint32_t>(scene_.verts.size());
            for (std::size_t i = 0; i < solid.positions.size(); ++i) {
                const Vec3f &p = solid.positions[i], &n = solid.normals[i], &c = solid.colors[i];
                scene_.verts.push_back({p.x, p.y, p.z, n.x, n.y, n.z, c.x, c.y, c.z, solid.uvs[i].x, solid.uvs[i].y, mat});
                scene_.bounds.expand(p);
            }
            for (uint32_t i : solid.indices) scene_.inds.push_back(base + i);
        });
    }

    // Awning or lit sign over the widest wall that faces the street.
    void street_front() {
        const bool shops = b_.zone == BuildingZone::Commercial, tower = b_.zone == BuildingZone::Downtown && glazed();
        if (!shops && !tower) return;
        const auto& o = tiers_.front().outline;
        Vec3f mid{};
        float width = 0.0f;
        for (std::size_t i = 0; i < o.size(); ++i) {
            const Vec3f &p = o[i], &q = o[(i + 1) % o.size()];
            const float facing = p.x - q.x;
            if (facing < 3.0f || std::abs(q.z - p.z) > facing * 0.2f || facing <= width) continue;
            width = facing;
            mid = (p + q) * 0.5f;
        }
        if (width <= 0.0f) return;
        static const Vec3f awning[3] = {{0.56f, 0.14f, 0.16f}, {0.14f, 0.34f, 0.22f}, {0.16f, 0.24f, 0.46f}};
        static const Vec3f neon[3] = {{0.22f, 0.85f, 1.00f}, {1.00f, 0.68f, 0.20f}, {1.00f, 0.32f, 0.48f}};
        const float y = std::max(2.7f, b_.floor_height_m - 0.25f);
        if (shops) {
            box({mid.x, y, mid.z + 0.55f}, width * 0.80f, 0.30f, 1.10f, awning[b_.id % 3u], kRoof);
        } else {
            box({mid.x, y, mid.z + 0.85f}, width * 0.58f, 0.30f, 1.70f, {0.22f, 0.25f, 0.30f}, kRoof);
            box({mid.x, y + 0.75f, mid.z + 0.12f}, width * 0.46f, 0.55f, 0.22f, neon[b_.id % 3u], kAccentLight);
        }
    }

    void landmark_crown() {
        for (std::size_t i = 0; i < tiers_.size(); ++i) {
            const float y = i + 1 < tiers_.size() ? static_cast<float>(tiers_[i + 1].first_floor) * b_.floor_height_m : height_;
            const auto ring = offset_polygon_xz(tiers_[i].outline, -0.15f);
            if (!ring.empty()) append_outline_walls(scene_, b_, ring, y - 0.8f, y - 0.1f, {0.25f, 0.88f, 1.0f}, kAccentLight);
        }
        const RoofSpot spot = roof_spot(tiers_.back());
        if (spot.width < 2.0f) return;
        box({spot.center.x, height_ + 10.5f, spot.center.z}, 0.55f, 20.0f, 0.55f, {0.82f, 0.86f, 0.92f}, kRoof);
        box({spot.center.x, height_ + 20.8f, spot.center.z}, 0.95f, 0.95f, 0.95f, {1.0f, 0.16f, 0.12f}, kAccentLight);
    }

    void rooftop() {
        const RoofSpot spot = roof_spot(tiers_.back());
        const float x = spot.center.x, z = spot.center.z, w = spot.width, d = spot.depth;
        if (b_.roof_style == RoofStyle::Gable || b_.roof_style == RoofStyle::Hip) {
            if (b_.zone != BuildingZone::Residential || w < 4.0f || d < 4.0f) return;
            const float cx = x + w * 0.28f, cz = z - d * 0.18f;
            const float top = roof_headroom_at(b_, cx, cz) + 1.3f;
            box({cx, height_ + top * 0.5f, cz}, 0.85f, top, 0.85f, {0.52f, 0.31f, 0.25f}, kRoof);
            return;
        }
        if (b_.roof_style != RoofStyle::FlatParapet || w < 5.0f || d < 5.0f) return;
        const Vec3f machine{0.30f, 0.32f, 0.36f};
        if (b_.zone == BuildingZone::Downtown) {
            if (floors_ >= 11u && w >= 9.0f && d >= 9.0f && b_.id % 2u == 0u) {
                const Vec3f marking{0.95f, 0.82f, 0.18f};
                box({x, height_ + 0.12f, z}, w * 0.72f, 0.16f, d * 0.72f, {0.26f, 0.28f, 0.31f}, 10.0f);
                for (float side : {-1.2f, 1.2f}) box({x + side, height_ + 0.24f, z}, 0.42f, 0.08f, 3.2f, marking, kAccentLight);
                box({x, height_ + 0.24f, z}, 2.0f, 0.08f, 0.42f, marking, kAccentLight);
                return;
            }
            box({x, height_ + 1.6f, z}, w * 0.46f, 3.2f, d * 0.46f, machine, kRoof);
            if (floors_ < 8u) return;
            box({x, height_ + 8.4f, z}, 0.35f, 10.4f, 0.35f, {0.72f, 0.74f, 0.78f}, kRoof);
            box({x, height_ + 13.8f, z}, 0.55f, 0.55f, 0.55f, {1.0f, 0.16f, 0.12f}, kAccentLight);
        } else if (b_.zone == BuildingZone::Industrial) {
            if (b_.id % 2u != 0u) return;
            box({x - w * 0.32f, height_ + 6.0f, z - d * 0.28f}, 1.35f, 12.0f, 1.35f, {0.64f, 0.24f, 0.20f}, kRoof);
            box({x - w * 0.32f, height_ + 12.3f, z - d * 0.28f}, 0.6f, 0.6f, 0.6f, {1.0f, 0.18f, 0.14f}, kAccentLight);
        } else if (b_.zone == BuildingZone::Commercial && b_.id % 3u == 0u) {
            const float tx = x - w * 0.22f, tz = z - d * 0.18f;
            box({tx, height_ + 0.9f, tz}, 1.4f, 1.8f, 1.4f, {0.22f, 0.23f, 0.25f}, kRoof);
            box({tx, height_ + 3.0f, tz}, 2.3f, 2.4f, 2.3f, {0.48f, 0.33f, 0.21f}, kRoof);
            box({tx, height_ + 4.5f, tz}, 2.6f, 0.6f, 2.6f, {0.26f, 0.27f, 0.30f}, kRoof);
        } else {
            box({x - w * 0.15f, height_ + 0.7f, z}, w * 0.28f, 1.4f, d * 0.28f, machine, kRoof);
            box({x + w * 0.22f, height_ + 0.6f, z}, w * 0.30f, 0.18f, d * 0.50f, {0.10f, 0.22f, 0.48f}, kGlass);
        }
    }

    SceneMesh& scene_;
    const BuildingSpec& b_;
    std::vector<BuildingTier> tiers_;
    uint32_t floors_;
    float height_;
    Vec3f wall_;
};

} // namespace

void append_outline_walls(SceneMesh& scene, const BuildingSpec& building, const std::vector<Vec3f>& outline, float y0,
                          float y1, const Vec3f& color, float mat) {
    if (outline.size() < 3 || y1 - y0 < 1e-3f) return;
    const float c = std::cos(building.yaw_rad), s = std::sin(building.yaw_rad);
    for (std::size_t i = 0; i < outline.size(); ++i) {
        const Vec3f &a = outline[i], &b = outline[(i + 1) % outline.size()];
        const float ex = b.x - a.x, ez = b.z - a.z, length = std::sqrt(ex * ex + ez * ez);
        if (length < 1e-4f) continue;
        const float lx = ez / length, lz = -ex / length;
        const float nx = lx * c - lz * s, nz = lx * s + lz * c;
        const Vec3f corners[4] = {building.local_to_world({b.x, y0, b.z}), building.local_to_world({a.x, y0, a.z}),
                                  building.local_to_world({a.x, y1, a.z}), building.local_to_world({b.x, y1, b.z})};
        const auto base = static_cast<uint32_t>(scene.verts.size());
        for (int k = 0; k < 4; ++k) {
            const Vec3f& p = corners[k];
            scene.verts.push_back({p.x, p.y, p.z, nx, 0.0f, nz, color.x, color.y, color.z, k == 0 || k == 3 ? 0.0f : length,
                                   k < 2 ? y0 : y1, mat});
            scene.bounds.expand(p);
        }
        scene.inds.insert(scene.inds.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
}

void append_outline_cap(SceneMesh& scene, const BuildingSpec& building, const std::vector<Vec3f>& outline, float y,
                        const Vec3f& color, float mat) {
    for (const auto& part : convex_parts_xz(outline)) {
        const auto base = static_cast<uint32_t>(scene.verts.size());
        for (const auto& p : part) {
            const Vec3f w = building.local_to_world({p.x, y, p.z});
            scene.verts.push_back({w.x, w.y, w.z, 0.0f, 1.0f, 0.0f, color.x, color.y, color.z, p.x, p.z, mat});
        }
        for (uint32_t k = 2; k < part.size(); ++k) scene.inds.insert(scene.inds.end(), {base, base + k, base + k - 1u});
    }
}

void append_building_shell(SceneMesh& scene, const BuildingSpec& building) {
    ShellBuilder(scene, building).build();
}

bool mesh_shows_buildings(const GeometryContainer& geo) {
    return geo.mesh && geo.mesh->vertex_count() > 0 &&
           (geo.mesh->material_name == "SeedxelCity" || geo.mesh->material_name.starts_with("SeedxelModularKit_"));
}

} // namespace sx::viewport::detail
