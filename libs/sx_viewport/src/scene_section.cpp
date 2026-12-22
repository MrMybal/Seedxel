#include "viewport_internal.hpp"
#include "sx/core/building_geometry.hpp"
#include "sx/core/hash.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>

namespace sx::viewport::detail {

namespace {

Vec3f facade_color(const std::string& material) {
    if (material == "brick") return {0.62f, 0.38f, 0.30f};
    if (material == "wood") return {0.58f, 0.44f, 0.30f};
    if (material == "glass") return {0.46f, 0.56f, 0.68f};
    return {0.80f, 0.77f, 0.70f};
}

Vec3f floor_finish(RoomType type) {
    switch (type) {
    case RoomType::LivingRoom:
    case RoomType::DiningRoom: return {0.56f, 0.40f, 0.26f};
    case RoomType::Bedroom:
    case RoomType::Attic: return {0.62f, 0.48f, 0.34f};
    case RoomType::Kitchen: return {0.74f, 0.70f, 0.62f};
    case RoomType::Bathroom:
    case RoomType::Restroom: return {0.70f, 0.78f, 0.80f};
    case RoomType::Office:
    case RoomType::MeetingRoom: return {0.36f, 0.42f, 0.50f};
    case RoomType::Shop: return {0.72f, 0.70f, 0.66f};
    case RoomType::Lobby: return {0.76f, 0.72f, 0.64f};
    case RoomType::Hallway: return {0.60f, 0.46f, 0.32f};
    default: return {0.54f, 0.54f, 0.53f};
    }
}

struct RoomLamp {
    const RoomSpec* room = nullptr;
    Vec3f position{}; // building frame
    bool lit = false;
};

class InteriorBuilder {
public:
    InteriorBuilder(SceneMesh& scene, const BuildingSpec& building, float section_y)
        : scene_(scene), b_(building), tiers_(building_tiers(building)), cut_(section_y - building.center.y) {}

    void build() {
        const float storey = std::max(1.0f, b_.floor_height_m);
        const auto cut_floor = static_cast<int>(std::floor(cut_ / storey));
        // Storeys hidden under the one that is cut open are a plain facade.
        const int first_open = std::max(0, cut_floor - 1);
        append_shell(static_cast<float>(first_open) * storey);

        const auto elements = build_structural_elements(b_, false);
        bool any = false;
        for (const auto& e : elements) {
            const auto floor = static_cast<int>(e.floor_index);
            if (floor < first_open || floor > cut_floor) continue;
            // Every building has foundations, even one without modules.
            any = any || e.world_center.y + e.half_extents.y > b_.center.y + 0.05f;
            collect_lamps(floor);
            const Vec3f half = e.half_extents;
            const Vec3f local = to_local(e.world_center);
            box(local, e.yaw_rad - b_.yaw_rad, {half.x * 2.0f, half.y * 2.0f, half.z * 2.0f}, element_color(e));
        }
        if (!any) {
            for (int f = first_open; f <= cut_floor; ++f) {
                collect_lamps(f);
                append_plain_storey(static_cast<float>(f) * storey, storey);
            }
        }

        for (const auto& plan : b_.floorplans) {
            const float y = floor_height(plan);
            if (y >= cut_ || y + storey * 1.05f < cut_ - storey) continue;
            collect_lamps(static_cast<int>(plan.floor_index));
            for (const auto& room : plan.rooms) {
                append_floor(room, y);
                for (const auto& f : room.furniture) append_furniture(f, y);
            }
        }
        for (const auto& door : b_.interior_doors) append_door(door);
    }

private:
    Vec3f to_local(const Vec3f& world) const {
        const float dx = world.x - b_.center.x, dz = world.z - b_.center.z;
        const float c = std::cos(b_.yaw_rad), s = std::sin(b_.yaw_rad);
        return {dx * c + dz * s, world.y - b_.center.y, -dx * s + dz * c};
    }

    // Height of a level above the ground floor.
    float floor_height(const FloorPlan& plan) const { return plan.elevation_y - b_.center.y; }

    // Basement levels are numbered downwards after the storeys and the attic.
    uint32_t level_above(uint32_t floor) const {
        const uint32_t basement = b_.floors + (b_.has_attic ? 1u : 0u);
        if (floor < basement) return floor + 1u;
        return floor == basement ? 0u : floor - 1u;
    }

    const BuildingTier& tier_at(float y) const {
        const auto floor = static_cast<uint32_t>(std::max(0.0f, y / std::max(1.0f, b_.floor_height_m) + 0.01f));
        std::size_t k = 0;
        for (std::size_t i = 0; i < tiers_.size(); ++i) {
            if (floor >= tiers_[i].first_floor) k = i;
        }
        return tiers_[k];
    }

    void collect_lamps(int floor) {
        if (floor == lamps_floor_) return;
        lamps_floor_ = floor;
        lamps_.clear();
        for (const auto& plan : b_.floorplans) {
            if (static_cast<int>(plan.floor_index) != floor) continue;
            const float y = floor_height(plan);
            for (const auto& room : plan.rooms) {
                RoomLamp lamp;
                lamp.room = &room;
                lamp.position = room.local_center(y + std::max(1.8f, std::min(room.height_m, b_.floor_height_m) - 0.35f));
                lamp.lit = hash_unit_f32(b_.id * 911u + 17u, room.id * 31u + plan.floor_index, 7u) < 0.72f;
                lamps_.push_back(lamp);
            }
        }
    }

    // Lamp light received at a point of the building frame, 0 when its room is dark.
    float light_at(const Vec3f& p, const Vec3f& n) const {
        const float qx = p.x + n.x * 0.2f, qz = p.z + n.z * 0.2f;
        for (const auto& lamp : lamps_) {
            const RoomSpec& r = *lamp.room;
            if (!lamp.lit || qx < r.min_x || qx > r.max_x || qz < r.min_z || qz > r.max_z) continue;
            const Vec3f d = lamp.position - p;
            const float d2 = d.x * d.x + d.y * d.y + d.z * d.z;
            const float cosine = (d.x * n.x + d.y * n.y + d.z * n.z) / std::sqrt(std::max(1e-4f, d2));
            return (0.18f + 0.82f * std::clamp(cosine, 0.0f, 1.0f)) * 7.0f / (7.0f + d2);
        }
        return 0.0f;
    }

    Vec3f element_color(const StructuralElement& e) const {
        switch (e.kind) {
        case StructuralKind::ExteriorWall:
        case StructuralKind::LoadBearingWall: return facade_color(e.material);
        case StructuralKind::Partition: return {0.86f, 0.84f, 0.79f};
        case StructuralKind::Glazing: return {0.42f, 0.56f, 0.66f};
        case StructuralKind::Stair: return {0.60f, 0.57f, 0.52f};
        case StructuralKind::Furniture: return {0.50f, 0.36f, 0.24f};
        default: return {0.66f, 0.65f, 0.63f};
        }
    }

    // Box in the building frame, cut at the section height. `yaw` is relative to the building.
    void box(const Vec3f& center, float yaw, const Vec3f& size, const Vec3f& color) {
        const float bottom = center.y - size.y * 0.5f;
        const float top = std::min(center.y + size.y * 0.5f, cut_);
        if (top - bottom < 0.004f) return;
        const auto first = scene_.verts.size();
        const Vec3f world = b_.local_to_world({center.x, (bottom + top) * 0.5f, center.z});
        append_arch_box(scene_.verts, scene_.inds, world, b_.yaw_rad + yaw, size.x, top - bottom, size.z, color,
                        kInteriorMaterial, kInteriorMaterial);
        const float c = std::cos(b_.yaw_rad), s = std::sin(b_.yaw_rad);
        for (std::size_t i = first; i < scene_.verts.size(); ++i) {
            auto& v = scene_.verts[i];
            const Vec3f n{v.nx * c + v.nz * s, v.ny, -v.nx * s + v.nz * c};
            v.u = light_at(to_local({v.px, v.py, v.pz}), n);
            v.v = 0.0f;
        }
        scene_.bounds.expand({world.x, b_.center.y + top, world.z});
    }

    void append_shell(float height) {
        if (height < 0.05f) return;
        const Vec3f color = facade_color(b_.facade_material);
        const float mat = b_.facade_material == "glass" || b_.zone == BuildingZone::Downtown ? 4.0f : 3.0f;
        const float storey = std::max(1.0f, b_.floor_height_m);
        for (std::size_t i = 0; i < tiers_.size(); ++i) {
            const float y0 = static_cast<float>(tiers_[i].first_floor) * storey;
            const float top = i + 1 < tiers_.size() ? static_cast<float>(tiers_[i + 1].first_floor) * storey : height;
            const float y1 = std::min(top, height);
            if (y1 <= y0) continue;
            append_outline_walls(scene_, b_, tiers_[i].outline, y0, y1, color, mat);
            if (y1 < height) append_outline_cap(scene_, b_, tiers_[i].outline, y1, {0.34f, 0.35f, 0.37f}, 5.0f);
        }
    }

    // Walls and a slab, for buildings generated without modular placements.
    void append_plain_storey(float y, float storey) {
        const Vec3f color = facade_color(b_.facade_material);
        const auto& outline = tier_at(y).outline;
        if (y >= cut_) return;
        const auto first = scene_.verts.size();
        append_outline_cap(scene_, b_, outline, y, {0.66f, 0.65f, 0.63f}, kInteriorMaterial);
        for (std::size_t i = first; i < scene_.verts.size(); ++i) {
            auto& v = scene_.verts[i];
            v.u = light_at(to_local({v.px, v.py, v.pz}), {0.0f, 1.0f, 0.0f});
            v.v = 0.0f;
        }
        const float t = 0.25f;
        for (std::size_t i = 0; i < outline.size(); ++i) {
            const Vec3f &a = outline[i], &b = outline[(i + 1) % outline.size()];
            const float ex = b.x - a.x, ez = b.z - a.z, length = std::sqrt(ex * ex + ez * ez);
            if (length < t) continue;
            const Vec3f inward{-ez / length * t * 0.5f, 0.0f, ex / length * t * 0.5f};
            box({(a.x + b.x) * 0.5f + inward.x, y + storey * 0.5f, (a.z + b.z) * 0.5f + inward.z}, std::atan2(ez, ex),
                {length, storey, t}, color);
        }
    }

    // Floor finish just above the slab, tessellated so that the pool of light under the lamp is visible.
    void append_floor(const RoomSpec& room, float y) {
        const float w = room.max_x - room.min_x, d = room.max_z - room.min_z;
        if (w < 0.1f || d < 0.1f) return;
        float top = y;
        for (const auto& p : b_.placements) {
            if (p.piece_id != "floor_slab" || p.floor_index != room.floor_index) continue;
            top = std::max(top, std::min(p.world_pos.y - b_.center.y + p.scale.y, y + 0.6f));
            break;
        }
        const float level = top + 0.02f;
        if (level >= cut_) return;
        const int nx = std::clamp(static_cast<int>(std::ceil(w)), 1, 24);
        const int nz = std::clamp(static_cast<int>(std::ceil(d)), 1, 24);
        const Vec3f color = floor_finish(room.type);
        const auto base = static_cast<uint32_t>(scene_.verts.size());
        const float inset = 0.06f;
        for (int j = 0; j <= nz; ++j) {
            for (int i = 0; i <= nx; ++i) {
                const Vec3f p{room.min_x + inset + (w - 2.0f * inset) * static_cast<float>(i) / static_cast<float>(nx), level,
                              room.min_z + inset + (d - 2.0f * inset) * static_cast<float>(j) / static_cast<float>(nz)};
                const Vec3f q = b_.local_to_world(p);
                scene_.verts.push_back({q.x, q.y, q.z, 0.0f, 1.0f, 0.0f, color.x, color.y, color.z,
                                        light_at(p, {0.0f, 1.0f, 0.0f}), 0.0f, kInteriorMaterial});
            }
        }
        for (int j = 0; j < nz; ++j) {
            for (int i = 0; i < nx; ++i) {
                // Stair wells and lift shafts stay open.
                const float cx = room.min_x + w * (static_cast<float>(i) + 0.5f) / static_cast<float>(nx);
                const float cz = room.min_z + d * (static_cast<float>(j) + 0.5f) / static_cast<float>(nz);
                const bool pierced = std::any_of(b_.vertical_cores.begin(), b_.vertical_cores.end(), [&](const auto& c) {
                    return level_above(c.from_floor) == room.floor_index && cx > c.min_x && cx < c.max_x && cz > c.min_z &&
                           cz < c.max_z;
                });
                if (pierced) continue;
                const uint32_t a = base + static_cast<uint32_t>(j * (nx + 1) + i);
                const uint32_t c = a + static_cast<uint32_t>(nx + 1);
                scene_.inds.insert(scene_.inds.end(), {a, c, a + 1, a + 1, c, c + 1});
            }
        }
    }

    void append_furniture(const InteriorFurniture& f, float floor_y) {
        const float c = std::cos(f.local_yaw), s = std::sin(f.local_yaw);
        const Vec3f size = f.size;
        const float base = floor_y + f.local_pos.y;
        // Part placed in the furniture frame: x and z from its centre, y from its base.
        const auto part = [&](float x, float y, float z, float w, float h, float d, const Vec3f& color) {
            box({f.local_pos.x + x * c - z * s, base + y + h * 0.5f, f.local_pos.z + x * s + z * c}, f.local_yaw,
                {w, h, d}, color);
        };
        const Vec3f wood{0.46f, 0.31f, 0.19f}, light_wood{0.68f, 0.52f, 0.34f}, white{0.88f, 0.87f, 0.84f};
        const Vec3f fabrics[4] = {{0.30f, 0.38f, 0.50f}, {0.55f, 0.32f, 0.26f}, {0.38f, 0.46f, 0.36f}, {0.62f, 0.56f, 0.46f}};
        const Vec3f fabric = fabrics[hash_u32(b_.id * 7u + static_cast<uint32_t>(std::abs(f.local_pos.x) * 10.0f)) % 4u];
        const auto is = [&](const char* word) { return f.kind.find(word) != std::string::npos; };
        const float w = size.x, h = size.y, d = size.z;
        const auto legs = [&](float height, const Vec3f& color) {
            const float t = std::min({0.07f, w * 0.2f, d * 0.2f});
            for (float sx : {-0.5f, 0.5f}) {
                for (float sz : {-0.5f, 0.5f}) part(sx * (w - t), 0.0f, sz * (d - t), t, height, t, color);
            }
        };
        if (is("bed")) {
            part(0, 0, 0, w, h * 0.45f, d, wood);
            part(0, h * 0.45f, 0, w * 0.94f, h * 0.35f, d * 0.96f, white);
            part(0, h * 0.62f, d * 0.12f, w * 0.96f, h * 0.24f, d * 0.68f, fabric);
            part(0, 0, -d * 0.48f, w, h * 1.4f, d * 0.05f, wood);
        } else if (is("sofa") || is("armchair") || is("couch")) {
            part(0, 0, 0, w, h * 0.5f, d, fabric);
            part(0, h * 0.5f, -d * 0.38f, w, h * 0.5f, d * 0.24f, fabric * 0.9f);
            for (float side : {-1.0f, 1.0f}) part(side * w * 0.45f, h * 0.5f, 0, w * 0.1f, h * 0.22f, d, fabric * 0.85f);
        } else if (is("chair") || is("stool")) {
            legs(h * 0.5f, wood);
            part(0, h * 0.48f, 0, w, h * 0.08f, d, light_wood);
            if (!is("stool")) part(0, h * 0.55f, -d * 0.45f, w, h * 0.45f, d * 0.1f, light_wood);
        } else if (is("table") || is("desk")) {
            legs(h * 0.92f, wood);
            part(0, h * 0.92f, 0, w, h * 0.08f, d, light_wood);
            if (is("desk")) part(0, h, -d * 0.2f, std::min(0.6f, w * 0.5f), 0.36f, 0.05f, {0.08f, 0.09f, 0.10f});
        } else if (is("shelf") || is("bookcase") || is("wardrobe") || is("cabinet")) {
            part(0, 0, -d * 0.42f, w, h, d * 0.16f, wood);
            for (float side : {-1.0f, 1.0f}) part(side * (w * 0.5f - 0.02f), 0, 0, 0.04f, h, d, wood);
            for (int k = 0; k <= 4; ++k) part(0, h * 0.24f * static_cast<float>(k), 0, w, 0.03f, d, light_wood);
        } else if (is("lamp")) {
            part(0, 0, 0, w * 0.6f, 0.04f, d * 0.6f, {0.18f, 0.18f, 0.20f});
            part(0, 0.04f, 0, 0.04f, h * 0.75f, 0.04f, {0.18f, 0.18f, 0.20f});
            part(0, h * 0.75f, 0, w, h * 0.25f, d, {0.96f, 0.88f, 0.66f});
        } else if (is("counter") || is("sink") || is("kitchen") || is("fridge") || is("stove")) {
            part(0, 0, 0, w, h * 0.94f, d, white);
            part(0, h * 0.94f, 0, w * 1.02f, h * 0.06f, d * 1.04f, {0.28f, 0.28f, 0.30f});
        } else if (is("toilet") || is("bath") || is("shower") || is("basin")) {
            part(0, 0, 0, w, h, d, {0.92f, 0.93f, 0.94f});
        } else {
            part(0, 0, 0, w, h, d, light_wood);
        }
    }

    void append_door(const DoorSpec& door) {
        const float storey = std::max(1.0f, b_.floor_height_m);
        const float y = door.local_pos.y;
        if (y >= cut_ || y + storey * 2.0f < cut_ || door.width_m < 0.2f) return;
        collect_lamps(static_cast<int>(door.floor_index));
        const float yaw = door.along_x ? 0.0f : 1.5707963f;
        const float c = std::cos(yaw), s = std::sin(yaw);
        const float half = door.width_m * 0.5f;
        const Vec3f frame{0.92f, 0.90f, 0.85f}, leaf{0.52f, 0.36f, 0.22f};
        const auto part = [&](float along, float across, float bottom, float w, float h, float d, float turn,
                              const Vec3f& color) {
            box({door.local_pos.x + along * c - across * s, y + bottom + h * 0.5f, door.local_pos.z + along * s + across * c},
                yaw + turn, {w, h, d}, color);
        };
        for (float side : {-1.0f, 1.0f}) part(side * half, 0.0f, 0.0f, 0.07f, door.height_m, 0.20f, 0.0f, frame);
        part(0.0f, 0.0f, door.height_m, door.width_m + 0.07f, 0.07f, 0.20f, 0.0f, frame);
        // The leaf stands open so that the passage reads from above.
        const float open = 1.2f;
        part(-half + std::cos(open) * half, std::sin(open) * half, 0.02f, door.width_m - 0.06f, door.height_m - 0.04f,
             0.045f, open, leaf);
    }

    SceneMesh& scene_;
    const BuildingSpec& b_;
    std::vector<BuildingTier> tiers_;
    float cut_; // section height in the building frame
    int lamps_floor_ = -1000;
    std::vector<RoomLamp> lamps_;
};

Vertex3D mix(const Vertex3D& a, const Vertex3D& b, float t) {
    const auto m = [t](float x, float y) { return x + (y - x) * t; };
    return {m(a.px, b.px), m(a.py, b.py), m(a.pz, b.pz), m(a.nx, b.nx), m(a.ny, b.ny), m(a.nz, b.nz),
            m(a.r, b.r),   m(a.g, b.g),   m(a.b, b.b),   m(a.u, b.u),   m(a.v, b.v),   a.mat_id};
}

} // namespace

void append_building_interior(SceneMesh& scene, const BuildingSpec& building, float section_y) {
    InteriorBuilder(scene, building, section_y).build();
}

void clip_scene_above(SceneMesh& scene, float section_y) {
    // Instances that stick out become ordinary triangles, the others stay instanced.
    std::vector<InstanceData> kept;
    std::vector<const InstanceData*> crossing;
    std::size_t crossing_triangles = 0;
    for (auto& proto : scene.prototypes) {
        const auto first = static_cast<uint32_t>(kept.size());
        for (uint32_t i = 0; i < proto.instance_count; ++i) {
            const InstanceData& d = scene.instances[proto.first_instance + i];
            if (d.py >= section_y) continue;
            const float reach = proto.radius * std::max({std::abs(d.sx), std::abs(d.sy), std::abs(d.sz)});
            if (instance_point(d, proto.center).y + reach <= section_y) {
                kept.push_back(d);
            } else {
                crossing.push_back(&d);
                crossing_triangles += proto.lods.front().index_count / 3u;
            }
        }
        proto.first_instance = first;
        proto.instance_count = static_cast<uint32_t>(kept.size()) - first;
    }
    const std::size_t lod = crossing_triangles < 1500000u ? 0u : (crossing_triangles < 5000000u ? 1u : 2u);
    for (const InstanceData* d : crossing) {
        const ScenePrototype& proto = scene.prototypes[d->prototype];
        const PrototypeLod& range = proto.lods[std::min(lod, proto.lods.size() - 1u)];
        const auto base = static_cast<uint32_t>(scene.verts.size());
        std::vector<uint32_t> remap(proto.verts.size(), UINT32_MAX);
        uint32_t next = base;
        for (uint32_t k = 0; k < range.index_count; ++k) {
            const uint32_t i = proto.inds[range.first_index + k];
            if (remap[i] == UINT32_MAX) {
                remap[i] = next++;
                Vertex3D v = proto.verts[i];
                const Vec3f p = instance_point(*d, {v.px, v.py, v.pz});
                const Vec3f n = instance_normal(*d, {v.nx, v.ny, v.nz});
                v.px = p.x; v.py = p.y; v.pz = p.z;
                v.nx = n.x; v.ny = n.y; v.nz = n.z;
                v.r *= d->r; v.g *= d->g; v.b *= d->b;
                scene.verts.push_back(v);
            }
            scene.inds.push_back(remap[i]);
        }
    }
    scene.instances = std::move(kept);

    std::vector<uint32_t> out;
    out.reserve(scene.inds.size());
    for (std::size_t t = 0; t + 2 < scene.inds.size(); t += 3) {
        const uint32_t tri[3] = {scene.inds[t], scene.inds[t + 1], scene.inds[t + 2]};
        const auto above = [&](uint32_t i) { return scene.verts[i].py > section_y; };
        const int count = static_cast<int>(above(tri[0])) + static_cast<int>(above(tri[1])) + static_cast<int>(above(tri[2]));
        if (count == 3) continue;
        if (count == 0) {
            out.insert(out.end(), {tri[0], tri[1], tri[2]});
            continue;
        }
        std::array<uint32_t, 4> polygon{};
        std::size_t n = 0;
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = tri[k], b = tri[(k + 1) % 3];
            if (!above(a)) polygon[n++] = a;
            if (above(a) != above(b)) {
                const Vertex3D va = scene.verts[a], vb = scene.verts[b];
                Vertex3D v = mix(va, vb, std::clamp((section_y - va.py) / (vb.py - va.py), 0.0f, 1.0f));
                v.py = section_y;
                polygon[n++] = static_cast<uint32_t>(scene.verts.size());
                scene.verts.push_back(v);
            }
        }
        for (std::size_t k = 2; k < n; ++k) out.insert(out.end(), {polygon[0], polygon[k - 1], polygon[k]});
    }
    scene.inds = std::move(out);

    std::vector<uint32_t> remap(scene.verts.size(), UINT32_MAX);
    std::vector<Vertex3D> used;
    used.reserve(scene.verts.size());
    for (uint32_t& i : scene.inds) {
        if (remap[i] == UINT32_MAX) {
            remap[i] = static_cast<uint32_t>(used.size());
            used.push_back(scene.verts[i]);
        }
        i = remap[i];
    }
    scene.verts = std::move(used);
    if (scene.bounds.valid) {
        scene.bounds.max_pt.y = std::min(scene.bounds.max_pt.y, section_y);
        scene.bounds.min_pt.y = std::min(scene.bounds.min_pt.y, section_y);
    }
}

} // namespace sx::viewport::detail
