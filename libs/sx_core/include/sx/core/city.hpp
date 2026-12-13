#pragma once

#include "sx/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sx {

struct PolyMesh;

// ============================================================================
// 1. City, Modular Buildings (Exterior + Coherent Full Interiors + Furniture)
// ============================================================================

enum class BuildingZone : uint8_t {
    Downtown = 0,
    Commercial = 1,
    Residential = 2,
    Industrial = 3,
    Park = 4,
};

enum class RoomType : uint8_t {
    Lobby = 0,
    Corridor = 1,
    Stairwell = 2,
    LivingRoom = 3,
    Kitchen = 4,
    Bedroom = 5,
    Bathroom = 6,
    Office = 7,
    Shop = 8,
    Storage = 9,
};

struct OpeningSpec {
    uint8_t wall_side = 0; // 0=+Z (front/street), 1=+X, 2=-Z (back), 3=-X
    float offset_m = 0.0f; // Center position along wall from corner
    float width_m = 1.4f;
    float height_m = 1.6f;
    uint32_t floor_index = 0;
    bool is_door = false;
};

struct InteriorFurniture {
    std::string kind; // "bed", "sofa", "table", "chair", "desk", "counter", "shelf", "lamp"
    Vec3f local_pos{0.0f, 0.0f, 0.0f};
    float local_yaw = 0.0f;
    Vec3f size{1.0f, 0.8f, 1.0f};
};

struct RoomSpec {
    uint32_t id = 0;
    uint32_t floor_index = 0;
    RoomType type = RoomType::LivingRoom;
    // Local coordinates in building frame [-w/2..+w/2], [-d/2..+d/2]
    float min_x = 0.0f;
    float max_x = 0.0f;
    float min_z = 0.0f;
    float max_z = 0.0f;
    float height_m = 3.0f;
    std::vector<uint32_t> connected_rooms;
    std::vector<InteriorFurniture> furniture;

    float area_m2() const { return (max_x - min_x) * (max_z - min_z); }
    Vec3f local_center(float floor_y) const {
        return {(min_x + max_x) * 0.5f, floor_y, (min_z + max_z) * 0.5f};
    }
};

struct FloorPlan {
    uint32_t floor_index = 0;
    float elevation_y = 0.0f;
    std::vector<RoomSpec> rooms;
};

struct ModularPlacement {
    std::string piece_id; // e.g. "wall_window", "wall_door", "wall_solid", "floor_slab", "roof", "stair", "partition"
    Vec3f world_pos{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;
    Vec3f scale{1.0f, 1.0f, 1.0f};
    uint32_t building_id = 0;
    uint32_t floor_index = 0;
    bool is_interior = false;
};

struct BuildingSpec {
    uint32_t id = 0;
    BuildingZone zone = BuildingZone::Residential;
    Vec3f center{0.0f, 0.0f, 0.0f}; // World center on ground
    float yaw_rad = 0.0f;           // Rotation so local +Z faces the street!
    float width_m = 12.0f;          // Along street frontage (local X)
    float depth_m = 12.0f;          // Perpendicular to street (local Z)
    uint32_t floors = 3;
    float floor_height_m = 3.2f;
    float foundation_depth_m = 2.0f;
    Vec3f entrance_world_pos{0.0f, 0.0f, 0.0f};
    std::vector<OpeningSpec> exterior_openings;
    std::vector<FloorPlan> floorplans;
    std::vector<ModularPlacement> placements;

    Vec3f local_to_world(const Vec3f& local) const;
};

struct StreetProp {
    std::string kind; // "bench", "streetlamp", "trash_bin", "bus_stop"
    Vec3f world_pos{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;
};

struct CityLayout {
    std::vector<BuildingSpec> buildings;
    std::vector<StreetProp> street_props;
    uint32_t window_partition_conflicts = 0; // Must be 0!

    bool empty() const { return buildings.empty(); }
    std::size_t total_rooms() const;
    std::size_t total_furniture() const;
    std::size_t total_modular_placements() const;
};

// ============================================================================
// 2. Multi-Agent Navigation, Traffic & Smart Objects (CyVekyr Adapter Ready)
// ============================================================================

enum NavAgentMask : uint8_t {
    NavAgent_Pedestrian = 1u << 0,
    NavAgent_Vehicle = 1u << 1,
    NavAgent_HeavyVehicle = 1u << 2,
    NavAgent_Special = 1u << 3,
};

struct NavWaypoint {
    uint32_t id = 0;
    Vec3f position{0.0f, 0.0f, 0.0f};
    uint8_t agent_mask = NavAgent_Pedestrian;
    bool is_building_entrance = false;
    bool is_interior = false;
    uint32_t building_id = 0;
    uint32_t room_id = 0;
};

struct NavLink {
    uint32_t from_id = 0;
    uint32_t to_id = 0;
    uint8_t agent_mask = NavAgent_Pedestrian;
    float speed_limit_kmh = 5.0f;
    float lane_width_m = 2.0f;
    bool is_crosswalk = false;
    bool is_stair = false;
    bool bidirectional = true;
};

struct SmartObjectSlot {
    uint32_t id = 0;
    std::string kind; // "bench_sit", "shop_browse", "bus_wait", "door_enter", "cover_point"
    Vec3f position{0.0f, 0.0f, 0.0f};
    Vec3f forward{0.0f, 0.0f, 1.0f};
    uint32_t building_id = 0;
};

struct NavigationGraph {
    std::vector<NavWaypoint> waypoints;
    std::vector<NavLink> links;
    std::vector<SmartObjectSlot> smart_objects;
    std::size_t reachable_entrances = 0;
    std::size_t total_entrances = 0;
    std::size_t reachable_rooms = 0;
    std::size_t total_rooms = 0;
    bool used_cyvekyr = false;

    bool empty() const { return waypoints.empty(); }
};

// ============================================================================
// 3. Centimeter-Scale Micro-Details & Storytelling
// ============================================================================

enum class MicroDetailKind : uint8_t {
    FallenLeaf = 0,
    Puddle = 1,
    Pebble = 2,
    Twig = 3,
    UrbanTrash = 4,
    CurbWeed = 5,
    WallMoss = 6,
};

struct MicroDetailSet {
    std::vector<Vec3f> positions;
    std::vector<Vec3f> normals;
    std::vector<float> yaw_radians;
    std::vector<float> scales_cm; // Centimeter scale (e.g. 4..35 cm)
    std::vector<MicroDetailKind> kinds;
    std::vector<float> accumulation_weight; // Higher in wind-trapped curb/wall pockets

    std::size_t count() const { return positions.size(); }
    bool empty() const { return positions.empty(); }
    std::size_t count_by_kind(MicroDetailKind k) const;
};

// ============================================================================
// 4. Fracture & Rigid-Body Destruction Simulation (Cyphys Adapter Ready)
// ============================================================================

struct FracturePiece {
    uint32_t id = 0;
    std::string material = "concrete"; // "concrete", "brick", "wood", "glass", "rebar"
    Vec3f half_extents{0.5f, 0.5f, 0.5f};
    float mass_kg = 250.0f;
    bool is_static_anchor = false;
    Vec3f initial_pos{0.0f, 0.0f, 0.0f};
    Vec3f final_pos{0.0f, 0.0f, 0.0f};
    Vec3f final_rot_rad{0.0f, 0.0f, 0.0f};
    Vec3f final_velocity{0.0f, 0.0f, 0.0f};
    bool is_sleeping = false;
};

struct BreakableConstraint {
    uint32_t piece_a = 0;
    uint32_t piece_b = 0;
    float strength_newtons = 50000.0f;
    bool broken = false;
};

struct SimFrameTransform {
    Vec3f pos{0.0f, 0.0f, 0.0f};
    Vec3f rot_rad{0.0f, 0.0f, 0.0f};
};

struct DestructionScene {
    std::vector<FracturePiece> pieces;
    std::vector<BreakableConstraint> constraints;
    uint32_t sim_frames = 0;
    float dt = 1.0f / 60.0f;
    // Flat [frame * pieces.size() + piece_idx] cache for dynamic playback / VAT export
    std::vector<SimFrameTransform> frame_transforms;
    std::vector<Vec3f> debris_positions;
    std::shared_ptr<const PolyMesh> baked_ruins_mesh;
    bool used_cyphys = false;

    bool empty() const { return pieces.empty(); }
    std::size_t broken_constraint_count() const;
};

} // namespace sx
