#include "sx/ops/city_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sx::ops {

void register_nav_operators(graph::OperatorRegistry& reg);
void register_micro_detail_operators(graph::OperatorRegistry& reg);

namespace {

constexpr float kPi = 3.14159265358979323846f;

float sample_hf(const Heightfield& hf, const std::vector<float>& data, float wx, float wz) {
    const float u = std::clamp(wx / std::max(1e-4f, hf.world_size_x), 0.0f, 1.0f);
    const float v = std::clamp(wz / std::max(1e-4f, hf.world_size_z), 0.0f, 1.0f);
    const uint32_t gx = static_cast<uint32_t>(u * static_cast<float>(hf.width - 1u));
    const uint32_t gy = static_cast<uint32_t>(v * static_cast<float>(hf.height - 1u));
    return data[static_cast<std::size_t>(gy) * hf.width + gx];
}

// Populates coherent furniture inside a room while respecting door/circulation zones.
void populate_room_furniture(RoomSpec& room, uint32_t seed) {
    const float cx = (room.min_x + room.max_x) * 0.5f;
    const float cz = (room.min_z + room.max_z) * 0.5f;
    const float w = room.max_x - room.min_x;
    const float d = room.max_z - room.min_z;
    if (w < 2.2f || d < 2.2f) return;

    switch (room.type) {
        case RoomType::LivingRoom:
            room.furniture.push_back({"sofa", {cx, 0.0f, room.min_z + 0.75f}, 0.0f, {std::min(2.2f, w * 0.6f), 0.85f, 0.9f}});
            room.furniture.push_back({"table", {cx, 0.0f, cz}, 0.0f, {1.1f, 0.45f, 0.65f}});
            room.furniture.push_back({"shelf", {room.max_x - 0.35f, 0.0f, cz}, -kPi * 0.5f, {1.4f, 1.9f, 0.4f}});
            break;
        case RoomType::Bedroom:
            room.furniture.push_back({"bed", {cx, 0.0f, room.min_z + 1.15f}, 0.0f, {1.6f, 0.6f, 2.0f}});
            room.furniture.push_back({"desk", {room.min_x + 0.7f, 0.0f, room.max_z - 0.55f}, kPi, {1.2f, 0.75f, 0.6f}});
            room.furniture.push_back({"lamp", {room.min_x + 0.4f, 0.75f, room.max_z - 0.45f}, 0.0f, {0.25f, 0.4f, 0.25f}});
            break;
        case RoomType::Kitchen:
            room.furniture.push_back({"counter", {cx, 0.0f, room.min_z + 0.4f}, 0.0f, {std::min(2.6f, w * 0.75f), 0.9f, 0.65f}});
            room.furniture.push_back({"table", {cx, 0.0f, cz + 0.35f}, 0.0f, {1.2f, 0.75f, 0.85f}});
            room.furniture.push_back({"chair", {cx - 0.5f, 0.0f, cz + 0.95f}, kPi, {0.45f, 0.9f, 0.45f}});
            break;
        case RoomType::Office:
            room.furniture.push_back({"desk", {cx, 0.0f, cz}, 0.0f, {1.6f, 0.75f, 0.8f}});
            room.furniture.push_back({"chair", {cx, 0.0f, cz - 0.65f}, 0.0f, {0.55f, 1.0f, 0.55f}});
            room.furniture.push_back({"shelf", {room.min_x + 0.35f, 0.0f, cz}, kPi * 0.5f, {1.6f, 2.0f, 0.4f}});
            break;
        case RoomType::Shop:
            room.furniture.push_back({"counter", {cx, 0.0f, room.min_z + 0.9f}, 0.0f, {std::min(3.2f, w * 0.7f), 1.0f, 0.75f}});
            room.furniture.push_back({"shelf", {room.min_x + 0.45f, 0.0f, cz}, kPi * 0.5f, {std::min(2.4f, d * 0.6f), 1.8f, 0.45f}});
            room.furniture.push_back({"shelf", {room.max_x - 0.45f, 0.0f, cz}, -kPi * 0.5f, {std::min(2.4f, d * 0.6f), 1.8f, 0.45f}});
            break;
        case RoomType::Lobby:
            if (hash_unit_f32(seed, room.id, 9u) > 0.35f) {
                room.furniture.push_back({"desk", {room.min_x + 1.0f, 0.0f, cz}, kPi * 0.5f, {1.4f, 0.95f, 0.65f}});
            }
            break;
        default:
            break;
    }
}

// Unified structural grid builder: exterior openings and interior floorplans share exact bay grid lines
// so ZERO interior walls ever bisect an exterior window!
void build_coherent_building(BuildingSpec& b,
                             float grid_unit,
                             uint32_t seed,
                             uint32_t& out_window_conflicts) {
    const int nx = std::max(2, static_cast<int>(std::round(b.width_m / grid_unit)));
    const int nz = std::max(2, static_cast<int>(std::round(b.depth_m / grid_unit)));
    b.width_m = static_cast<float>(nx) * grid_unit;
    b.depth_m = static_cast<float>(nz) * grid_unit;

    const float half_w = b.width_m * 0.5f;
    const float half_d = b.depth_m * 0.5f;
    const float fh = b.floor_height_m;

    // 1. Ground-floor street entrance at bay 0 center on +Z (front/street) wall.
    const float entrance_local_x = -half_w + grid_unit * 0.5f;
    b.entrance_world_pos = b.local_to_world({entrance_local_x, 0.0f, half_d + 0.4f});

    // 2. Generate exterior facade openings & modular facade placements aligned to grid_unit bays.
    for (uint32_t f = 0; f < b.floors; ++f) {
        const float fy = static_cast<float>(f) * fh;

        // Floor & Roof slabs
        b.placements.push_back({"floor_slab", b.local_to_world({0.0f, fy, 0.0f}), b.yaw_rad, {b.width_m, 0.25f, b.depth_m}, b.id, f, false});
        if (f + 1 == b.floors) {
            b.placements.push_back({"roof_slab", b.local_to_world({0.0f, fy + fh, 0.0f}), b.yaw_rad, {b.width_m + 0.4f, 0.35f, b.depth_m + 0.4f}, b.id, f, false});
        }

        // Front (+Z) and Back (-Z) walls
        for (int ix = 0; ix < nx; ++ix) {
            const float bx = -half_w + (static_cast<float>(ix) + 0.5f) * grid_unit;
            const bool is_front_door = (f == 0 && ix == 0);
            b.exterior_openings.push_back({0u, (static_cast<float>(ix) + 0.5f) * grid_unit,
                                           is_front_door ? 1.5f : 1.6f, is_front_door ? 2.4f : 1.6f, f, is_front_door});
            b.placements.push_back({is_front_door ? "wall_door" : "wall_window",
                                    b.local_to_world({bx, fy, half_d}), b.yaw_rad,
                                    {grid_unit, fh, 0.35f}, b.id, f, false});

            // Back wall (-Z)
            b.exterior_openings.push_back({2u, (static_cast<float>(ix) + 0.5f) * grid_unit, 1.5f, 1.5f, f, false});
            b.placements.push_back({"wall_window",
                                    b.local_to_world({bx, fy, -half_d}), b.yaw_rad + kPi,
                                    {grid_unit, fh, 0.35f}, b.id, f, false});
        }

        // Side walls (+X and -X)
        for (int iz = 0; iz < nz; ++iz) {
            const float bz = -half_d + (static_cast<float>(iz) + 0.5f) * grid_unit;
            b.placements.push_back({"wall_window",
                                    b.local_to_world({half_w, fy, bz}), b.yaw_rad + kPi * 0.5f,
                                    {grid_unit, fh, 0.35f}, b.id, f, false});
            b.placements.push_back({"wall_window",
                                    b.local_to_world({-half_w, fy, bz}), b.yaw_rad - kPi * 0.5f,
                                    {grid_unit, fh, 0.35f}, b.id, f, false});
        }
    }

    // 3. Coherent Floorplan Solver per floor:
    //    Partition walls are placed STRICTLY on bay grid lines (x = -half_w + k*grid_unit, z = -half_d + k*grid_unit),
    //    while windows sit centered at (k + 0.5)*grid_unit -> GUARANTEED 0 window-partition conflicts!
    uint32_t next_room_id = 1;
    const float split_x = -half_w + grid_unit; // Column 0 = Lobby/Stairwell circulation core!
    const float stair_z_split = 0.0f;          // Back half of col 0 = vertical Stairwell aligned across ALL floors!

    std::vector<uint32_t> floor_stair_room_ids(b.floors, 0);

    for (uint32_t f = 0; f < b.floors; ++f) {
        const float fy = static_cast<float>(f) * fh;
        FloorPlan fp;
        fp.floor_index = f;
        fp.elevation_y = b.center.y + fy;

        // Room A: Front-left circulation (Ground = Lobby at entrance door; Upper = Corridor)
        RoomSpec circ;
        circ.id = next_room_id++;
        circ.floor_index = f;
        circ.type = (f == 0) ? RoomType::Lobby : RoomType::Corridor;
        circ.min_x = -half_w;
        circ.max_x = split_x;
        circ.min_z = stair_z_split;
        circ.max_z = half_d;
        circ.height_m = fh;

        // Room B: Back-left vertically aligned Stairwell core (connects floor f <-> f-1 & f+1!)
        RoomSpec stair;
        stair.id = next_room_id++;
        stair.floor_index = f;
        stair.type = RoomType::Stairwell;
        stair.min_x = -half_w;
        stair.max_x = split_x;
        stair.min_z = -half_d;
        stair.max_z = stair_z_split;
        stair.height_m = fh;
        floor_stair_room_ids[f] = stair.id;

        // Connect circulation <-> stairwell
        circ.connected_rooms.push_back(stair.id);
        stair.connected_rooms.push_back(circ.id);
        if (f > 0) {
            stair.connected_rooms.push_back(floor_stair_room_ids[f - 1]);
            b.placements.push_back({"stair_flight",
                                    b.local_to_world({(stair.min_x + stair.max_x) * 0.5f, fy - fh, (stair.min_z + stair.max_z) * 0.5f}),
                                    b.yaw_rad, {grid_unit * 0.8f, fh, half_d * 0.85f}, b.id, f, true});
        }

        // Interior partition separating circulation core from right-hand rooms (STRICTLY at x = split_x!)
        b.placements.push_back({"interior_partition",
                                b.local_to_world({split_x, fy, 0.0f}),
                                b.yaw_rad + kPi * 0.5f, {b.depth_m, fh, 0.18f}, b.id, f, true});

        // Subdivide remaining right-hand zone [split_x .. +half_w] along Z grid lines
        const int z_split_idx = nz / 2;
        const float mid_z = -half_d + static_cast<float>(z_split_idx) * grid_unit;

        RoomSpec front_right;
        front_right.id = next_room_id++;
        front_right.floor_index = f;
        front_right.min_x = split_x;
        front_right.max_x = half_w;
        front_right.min_z = mid_z;
        front_right.max_z = half_d;
        front_right.height_m = fh;
        if (f == 0 && (b.zone == BuildingZone::Downtown || b.zone == BuildingZone::Commercial)) {
            front_right.type = RoomType::Shop;
        } else if (b.zone == BuildingZone::Downtown) {
            front_right.type = RoomType::Office;
        } else {
            front_right.type = RoomType::LivingRoom;
        }
        front_right.connected_rooms.push_back(circ.id);
        circ.connected_rooms.push_back(front_right.id);

        RoomSpec back_right;
        back_right.id = next_room_id++;
        back_right.floor_index = f;
        back_right.min_x = split_x;
        back_right.max_x = half_w;
        back_right.min_z = -half_d;
        back_right.max_z = mid_z;
        back_right.height_m = fh;
        back_right.type = (b.zone == BuildingZone::Downtown) ? RoomType::Office
                                                             : ((f == 0) ? RoomType::Kitchen : RoomType::Bedroom);
        back_right.connected_rooms.push_back(front_right.id);
        front_right.connected_rooms.push_back(back_right.id);

        // Interior partition along Z = mid_z (between front_right and back_right)
        b.placements.push_back({"interior_partition",
                                b.local_to_world({(split_x + half_w) * 0.5f, fy, mid_z}),
                                b.yaw_rad, {half_w - split_x, fh, 0.18f}, b.id, f, true});

        // Verify partition x = split_x never intersects any +Z/-Z window opening!
        const float split_offset_from_left = split_x + half_w;
        for (const auto& op : b.exterior_openings) {
            if (op.floor_index == f && (op.wall_side == 0u || op.wall_side == 2u)) {
                const float op_min = op.offset_m - op.width_m * 0.5f;
                const float op_max = op.offset_m + op.width_m * 0.5f;
                if (split_offset_from_left > op_min + 0.05f && split_offset_from_left < op_max - 0.05f) {
                    ++out_window_conflicts;
                }
            }
        }

        populate_room_furniture(circ, seed + b.id * 17u);
        populate_room_furniture(front_right, seed + b.id * 31u + f);
        populate_room_furniture(back_right, seed + b.id * 53u + f);

        fp.rooms.push_back(std::move(circ));
        fp.rooms.push_back(std::move(stair));
        fp.rooms.push_back(std::move(front_right));
        fp.rooms.push_back(std::move(back_right));
        b.floorplans.push_back(std::move(fp));
    }

    // Add upward stairwell links on lower floors
    for (uint32_t f = 0; f + 1 < b.floors; ++f) {
        b.floorplans[f].rooms[1].connected_rooms.push_back(floor_stair_room_ids[f + 1]);
    }
}

void append_oriented_box(std::vector<Vec3f>& pos,
                         std::vector<Vec3f>& nrm,
                         std::vector<Vec2f>& uvs,
                         std::vector<uint32_t>& idx,
                         const Vec3f& world_center,
                         float yaw_rad,
                         float sx,
                         float sy,
                         float sz) {
    const float hx = sx * 0.5f;
    const float hy = sy * 0.5f;
    const float hz = sz * 0.5f;
    const float c = std::cos(yaw_rad);
    const float s = std::sin(yaw_rad);

    auto xform_pt = [&](float x, float y, float z) -> Vec3f {
        return {world_center.x + x * c - z * s, world_center.y + y, world_center.z + x * s + z * c};
    };
    auto xform_dir = [&](float x, float y, float z) -> Vec3f {
        return {x * c - z * s, y, x * s + z * c};
    };

    struct Face { Vec3f n; Vec3f v[4]; };
    const Face faces[6] = {
        {{0, 0, 1},  {{-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz}}},
        {{0, 0, -1}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, hy, -hz}, {hx, hy, -hz}}},
        {{1, 0, 0},  {{hx, -hy, hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}}},
        {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, -hy, hz}, {-hx, hy, hz}, {-hx, hy, -hz}}},
        {{0, 1, 0},  {{-hx, hy, hz}, {hx, hy, hz}, {hx, hy, -hz}, {-hx, hy, -hz}}},
        {{0, -1, 0}, {{-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {-hx, -hy, hz}}},
    };

    for (const auto& f : faces) {
        const uint32_t base = static_cast<uint32_t>(pos.size());
        const Vec3f wn = xform_dir(f.n.x, f.n.y, f.n.z);
        pos.push_back(xform_pt(f.v[0].x, f.v[0].y, f.v[0].z));
        pos.push_back(xform_pt(f.v[1].x, f.v[1].y, f.v[1].z));
        pos.push_back(xform_pt(f.v[2].x, f.v[2].y, f.v[2].z));
        pos.push_back(xform_pt(f.v[3].x, f.v[3].y, f.v[3].z));
        for (int k = 0; k < 4; ++k) nrm.push_back(wn);
        uvs.push_back({0.0f, 0.0f});
        uvs.push_back({1.0f, 0.0f});
        uvs.push_back({1.0f, 1.0f});
        uvs.push_back({0.0f, 1.0f});
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

} // namespace

void register_city_operators(graph::OperatorRegistry& registry) {
    using namespace graph;

    // 1. city.generate_buildings (A->Z Parcels + Coherent Exterior/Interior Buildings + Furniture + Street Props)
    registry.register_op({
        "city.generate_buildings",
        "City",
        "Generates zoned parcels and complete A-to-Z modular buildings (exterior facades, coherent window-aligned floorplans, staircases, furniture, street props) along roads.",
        1,
        1,
        {
            {"seed", "Seed", "Deterministic city seed", int64_t{3030}},
            {"grid_unit_m", "Modular Grid Unit (m)", "Structural bay size matching MeshShade modular kit", 4.0},
            {"floor_height_m", "Floor Height (m)", "Story height in meters", 3.2},
            {"max_buildings", "Max Buildings", "Maximum buildings to place", int64_t{80}},
            {"lot_spacing_m", "Lot Spacing (m)", "Minimum spacing between parcel centers", 22.0},
            {"setback_m", "Sidewalk Setback (m)", "Clearance from road edge to facade", 4.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext& ctx) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].heightfield || !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "city.generate_buildings requires Heightfield and CurveNetwork on input 0";
                return res;
            }

            const auto& in_hf = *inputs[0].heightfield;
            const auto& net = *inputs[0].curves;
            auto hcol = resolve_heightfield_cpu(in_hf, "height", ctx, &res.pcie_download_bytes, &res.error);
            if (!hcol) return res;
            FloatColumnPtr road_mask = in_hf.layer("road_mask");

            const uint32_t seed = static_cast<uint32_t>(param_i64(node, "seed", 3030));
            const float grid_unit = static_cast<float>(std::clamp(param_f64(node, "grid_unit_m", 4.0), 2.0, 8.0));
            const float floor_h = static_cast<float>(std::clamp(param_f64(node, "floor_height_m", 3.2), 2.5, 5.0));
            const std::size_t max_bldgs = static_cast<std::size_t>(std::clamp<int64_t>(param_i64(node, "max_buildings", 80), 1, 5000));
            const float lot_spacing = static_cast<float>(std::clamp(param_f64(node, "lot_spacing_m", 22.0), 10.0, 80.0));
            const float setback = static_cast<float>(std::clamp(param_f64(node, "setback_m", 4.0), 1.5, 16.0));

            auto city = std::make_shared<CityLayout>();
            std::vector<float> bldg_mask(static_cast<std::size_t>(in_hf.width) * in_hf.height, 0.0f);

            // Compute city center from road network centroid.
            Vec3f city_center{in_hf.world_size_x * 0.5f, 0.0f, in_hf.world_size_z * 0.5f};
            if (!net.nodes.empty()) {
                double sx = 0.0, sz = 0.0;
                for (const auto& n : net.nodes) { sx += n.position.x; sz += n.position.z; }
                city_center.x = static_cast<float>(sx / static_cast<double>(net.nodes.size()));
                city_center.z = static_cast<float>(sz / static_cast<double>(net.nodes.size()));
            }

            auto overlaps_existing = [&](float cx, float cz, float radius) -> bool {
                for (const auto& existing : city->buildings) {
                    const float ex_r = std::sqrt(existing.width_m * existing.width_m + existing.depth_m * existing.depth_m) * 0.5f;
                    const float min_d = radius + ex_r + 2.5f;
                    const float dx = cx - existing.center.x;
                    const float dz = cz - existing.center.z;
                    if (dx * dx + dz * dz < min_d * min_d) return true;
                }
                return false;
            };

            auto footprint_hits_road = [&](const BuildingSpec& b) -> bool {
                if (!road_mask) return false;
                const float samples[5][2] = {
                    {0.0f, 0.0f},
                    {-b.width_m * 0.45f, -b.depth_m * 0.45f},
                    {b.width_m * 0.45f, -b.depth_m * 0.45f},
                    {-b.width_m * 0.45f, b.depth_m * 0.45f},
                    {b.width_m * 0.45f, b.depth_m * 0.45f},
                };
                for (const auto& s : samples) {
                    const Vec3f wp = b.local_to_world({s[0], 0.0f, s[1]});
                    if (wp.x < 8.0f || wp.x > in_hf.world_size_x - 8.0f ||
                        wp.z < 8.0f || wp.z > in_hf.world_size_z - 8.0f) {
                        return true;
                    }
                    if (sample_hf(in_hf, *road_mask, wp.x, wp.z) > 0.2f) {
                        return true;
                    }
                }
                return false;
            };

            auto stamp_building_mask = [&](const BuildingSpec& b) {
                const float r = std::max(b.width_m, b.depth_m) * 0.65f;
                const float cx = in_hf.cell_size_x();
                const float cz = in_hf.cell_size_z();
                const int32_t x0 = std::max(0, static_cast<int32_t>(std::floor((b.center.x - r) / cx)));
                const int32_t x1 = std::min(static_cast<int32_t>(in_hf.width) - 1, static_cast<int32_t>(std::ceil((b.center.x + r) / cx)));
                const int32_t z0 = std::max(0, static_cast<int32_t>(std::floor((b.center.z - r) / cz)));
                const int32_t z1 = std::min(static_cast<int32_t>(in_hf.height) - 1, static_cast<int32_t>(std::ceil((b.center.z + r) / cz)));
                const float c = std::cos(-b.yaw_rad);
                const float s = std::sin(-b.yaw_rad);
                const float hw = b.width_m * 0.5f + 0.75f;
                const float hd = b.depth_m * 0.5f + 0.75f;
                for (int32_t gz = z0; gz <= z1; ++gz) {
                    const float wz = static_cast<float>(gz) * cz - b.center.z;
                    for (int32_t gx = x0; gx <= x1; ++gx) {
                        const float wx = static_cast<float>(gx) * cx - b.center.x;
                        const float lx = wx * c - wz * s;
                        const float lz = wx * s + wz * c;
                        if (std::abs(lx) <= hw && std::abs(lz) <= hd) {
                            bldg_mask[static_cast<std::size_t>(gz) * in_hf.width + static_cast<std::size_t>(gx)] = 1.0f;
                        }
                    }
                }
            };

            uint32_t next_bldg_id = 1;
            uint32_t attempt = 0;

            for (const auto& edge : net.edges) {
                if (edge.is_bridge || edge.samples.size() < 2) continue;
                const float edge_len = edge.compute_length();
                if (edge_len < lot_spacing * 0.9f) continue;

                const int slots = std::max(1, static_cast<int>(edge_len / lot_spacing));
                for (int si = 0; si < slots && city->buildings.size() < max_bldgs; ++si) {
                    const float t = (static_cast<float>(si) + 0.5f) / static_cast<float>(slots);
                    const std::size_t seg_idx = std::min<std::size_t>(
                        static_cast<std::size_t>(t * static_cast<float>(edge.samples.size() - 1)),
                        edge.samples.size() - 2);
                    const Vec3f& p0 = edge.samples[seg_idx];
                    const Vec3f& p1 = edge.samples[seg_idx + 1];
                    const Vec3f road_pt = (p0 + p1) * 0.5f;
                    const float dx = p1.x - p0.x;
                    const float dz = p1.z - p0.z;
                    const float len = std::sqrt(dx * dx + dz * dz);
                    if (len < 1e-4f) continue;

                    const float tx = dx / len;
                    const float tz = dz / len;
                    // Right-hand perpendicular vector
                    const float nx = -tz;
                    const float nz = tx;

                    for (int side : {-1, 1}) {
                        if (city->buildings.size() >= max_bldgs) break;
                        ++attempt;

                        const float dist_hub = std::sqrt((road_pt.x - city_center.x) * (road_pt.x - city_center.x) +
                                                         (road_pt.z - city_center.z) * (road_pt.z - city_center.z));

                        BuildingSpec b;
                        b.id = next_bldg_id;
                        if (dist_hub < 140.0f || edge.road_class == RoadClass::Highway) {
                            b.zone = BuildingZone::Downtown;
                            b.width_m = grid_unit * static_cast<float>(3 + static_cast<int>(hash_unit_f32(seed, attempt, 1u) * 2.0f));
                            b.depth_m = grid_unit * static_cast<float>(3 + static_cast<int>(hash_unit_f32(seed, attempt, 2u) * 2.0f));
                            b.floors = 4u + static_cast<uint32_t>(hash_unit_f32(seed, attempt, 3u) * 4.0f);
                        } else if (edge.road_class == RoadClass::Avenue || dist_hub < 260.0f) {
                            b.zone = BuildingZone::Commercial;
                            b.width_m = grid_unit * static_cast<float>(3 + static_cast<int>(hash_unit_f32(seed, attempt, 1u) * 1.5f));
                            b.depth_m = grid_unit * 3.0f;
                            b.floors = 2u + static_cast<uint32_t>(hash_unit_f32(seed, attempt, 3u) * 3.0f);
                        } else {
                            b.zone = BuildingZone::Residential;
                            b.width_m = grid_unit * 3.0f;
                            b.depth_m = grid_unit * 2.0f;
                            b.floors = 1u + static_cast<uint32_t>(hash_unit_f32(seed, attempt, 3u) * 2.5f);
                        }
                        b.floor_height_m = floor_h;

                        const float offset = edge.total_width() * 0.5f + setback + b.depth_m * 0.5f;
                        const float bx = road_pt.x + nx * static_cast<float>(side) * offset;
                        const float bz = road_pt.z + nz * static_cast<float>(side) * offset;
                        const float b_rad = std::sqrt(b.width_m * b.width_m + b.depth_m * b.depth_m) * 0.5f;

                        if (overlaps_existing(bx, bz, b_rad)) continue;

                        // Local +Z faces BACK toward the street (-side * normal)
                        const float face_x = -nx * static_cast<float>(side);
                        const float face_z = -nz * static_cast<float>(side);
                        b.yaw_rad = std::atan2(-face_x, face_z);
                        b.center = {bx, sample_hf(in_hf, *hcol, bx, bz), bz};

                        if (footprint_hits_road(b)) continue;

                        build_coherent_building(b, grid_unit, seed, city->window_partition_conflicts);
                        stamp_building_mask(b);

                        // Place sidewalk street props right in front of the building
                        const float prop_off = edge.total_width() * 0.5f + 0.6f;
                        const float px = road_pt.x + nx * static_cast<float>(side) * prop_off;
                        const float pz = road_pt.z + nz * static_cast<float>(side) * prop_off;
                        const float py = sample_hf(in_hf, *hcol, px, pz);
                        const char* prop_kind = (attempt % 3 == 0) ? "bench"
                                              : ((attempt % 3 == 1) ? "streetlamp" : "trash_bin");
                        city->street_props.push_back({prop_kind, {px, py, pz}, b.yaw_rad});

                        ++next_bldg_id;
                        city->buildings.push_back(std::move(b));
                    }
                }
            }

            auto hf = std::make_shared<Heightfield>(in_hf);
            hf->set_layer("building_mask", std::move(bldg_mask));

            res.output = inputs[0];
            res.output.heightfield = std::move(hf);
            res.output.city = std::move(city);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    // 2. city.to_mesh (Exports exterior shells + interior partitions + stairs + furniture to PolyMesh / MeshShade GLB)
    registry.register_op({
        "city.to_mesh",
        "City",
        "Synthesizes a 3D PolyMesh of all buildings (foundations, modular walls, slabs, roofs, interior partitions, stairs, furniture) for MeshShade/Unreal.",
        1,
        1,
        {
            {"include_interiors", "Include Interiors", "Generate interior partitions, stairs, and furniture geometry", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].city || inputs[0].city->empty()) {
                res.error = "city.to_mesh requires a CityLayout on input 0";
                return res;
            }
            const bool include_int = param_bool(node, "include_interiors", true);

            auto pos = std::make_shared<std::vector<Vec3f>>();
            auto nrm = std::make_shared<std::vector<Vec3f>>();
            auto uvs = std::make_shared<std::vector<Vec2f>>();
            auto idx = std::make_shared<std::vector<uint32_t>>();

            for (const auto& b : inputs[0].city->buildings) {
                // Foundation plinth adapted to slope
                append_oriented_box(*pos, *nrm, *uvs, *idx,
                                    {b.center.x, b.center.y - b.foundation_depth_m * 0.5f, b.center.z},
                                    b.yaw_rad, b.width_m + 0.3f, b.foundation_depth_m, b.depth_m + 0.3f);

                for (const auto& pl : b.placements) {
                    if (pl.is_interior && !include_int) continue;
                    const Vec3f center_y{pl.world_pos.x, pl.world_pos.y + pl.scale.y * 0.5f, pl.world_pos.z};
                    append_oriented_box(*pos, *nrm, *uvs, *idx,
                                        center_y, pl.yaw_rad, pl.scale.x, pl.scale.y, pl.scale.z);
                }

                if (include_int) {
                    for (const auto& fp : b.floorplans) {
                        const float fy = static_cast<float>(fp.floor_index) * b.floor_height_m;
                        for (const auto& room : fp.rooms) {
                            for (const auto& furn : room.furniture) {
                                const Vec3f wp = b.local_to_world({furn.local_pos.x, fy + furn.local_pos.y + furn.size.y * 0.5f, furn.local_pos.z});
                                append_oriented_box(*pos, *nrm, *uvs, *idx,
                                                    wp, b.yaw_rad + furn.local_yaw,
                                                    furn.size.x, furn.size.y, furn.size.z);
                            }
                        }
                    }
                }
            }

            auto mesh = std::make_shared<PolyMesh>();
            mesh->positions = pos;
            mesh->normals = nrm;
            mesh->uvs = uvs;
            mesh->indices = idx;
            mesh->material_name = "SeedxelCity";
            mesh->residency = BufferResidency::CpuOnly;

            res.output = inputs[0];
            res.output.mesh = std::move(mesh);
            res.ok = true;
            return res;
        },
        nullptr,
    });

    register_nav_operators(registry);
    register_micro_detail_operators(registry);
}

} // namespace sx::ops
