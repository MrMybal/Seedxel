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
    Historic = 5,
};

enum class BuildingFootprintShape : uint8_t {
    Rectangular = 0,
    LShape = 1,
    UShapeCourtyard = 2,
    Cylindrical = 3,
    SteppedTower = 4,
    IndustrialHall = 5,
    Polygonal = 6,
};

enum class RoofStyle : uint8_t {
    FlatParapet = 0,
    Gable = 1,
    Hip = 2,
    Mansard = 3,
    DomeCrown = 4,
    Sawtooth = 5,
};

enum class CivicLandmarkKind : uint8_t {
    None = 0,
    Cathedral = 1,
    CityHall = 2,
    Stadium = 3,
    TrainStation = 4,
    ConstructionSite = 5,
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
    std::vector<Vec3f> polygon; // Exact polygon-clipped room boundary in world XZ (walkable corners!)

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
    BuildingFootprintShape shape = BuildingFootprintShape::Rectangular;
    RoofStyle roof_style = RoofStyle::FlatParapet;
    CivicLandmarkKind civic_kind = CivicLandmarkKind::None;
    uint32_t district_id = 0;
    uint32_t block_id = 0;
    uint32_t parcel_id = 0;
    bool is_corner = false;
    bool is_landmark = false;
    bool has_balconies = false;
    bool has_ground_arcades = false;
    bool has_dormers = false;
    bool has_corner_turret = false;
    float wing_ratio = 0.55f;
    uint32_t setback_floors = 0;
    Vec3f center{0.0f, 0.0f, 0.0f}; // World center on ground
    // Rotation so local +Z faces the street. Convention shared by every yaw_rad of the city data (buildings,
    // modular placements, furniture, kit instances, colliders): local +X -> world (cos, 0, +sin),
    // local +Z -> world (-sin, 0, cos). See local_to_world().
    float yaw_rad = 0.0f;
    float width_m = 12.0f;          // Along street frontage (local X)
    float depth_m = 12.0f;          // Perpendicular to street (local Z)
    uint32_t floors = 3;
    float floor_height_m = 3.2f;
    float foundation_depth_m = 2.0f;
    Vec3f entrance_world_pos{0.0f, 0.0f, 0.0f};
    std::vector<OpeningSpec> exterior_openings;
    std::vector<FloorPlan> floorplans;
    std::vector<ModularPlacement> placements;
    std::vector<Vec3f> footprint_polygon; // Optional exact world-space CCW polygon (wall-to-wall Haussmann / chamfered lots)

    Vec3f local_to_world(const Vec3f& local) const;
    // Extent, in the building's local XZ frame, of everything the building occupies on the ground: the exact
    // footprint polygon when present, otherwise the width x depth rectangle plus the L / U wings that city.to_mesh
    // emits behind it.
    void local_footprint_bounds(float& min_x, float& max_x, float& min_z, float& max_z) const;
};

struct UrbanDistrict {
    uint32_t id = 0;
    BuildingZone zone = BuildingZone::Residential;
    Vec3f center{0.0f, 0.0f, 0.0f};
    float radius_m = 120.0f;
    std::string name;
};

struct CityBlock {
    uint32_t id = 0;
    uint32_t district_id = 0;
    BuildingZone zone = BuildingZone::Residential;
    std::vector<Vec3f> polygon;
    Vec3f centroid{0.0f, 0.0f, 0.0f};
    float area_m2 = 0.0f;
    float target_elevation = 0.0f;
    bool is_park = false;
};

struct CityParcel {
    uint32_t id = 0;
    uint32_t block_id = 0;
    uint32_t district_id = 0;
    BuildingZone zone = BuildingZone::Residential;
    Vec3f center{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;
    float width_m = 12.0f;
    float depth_m = 12.0f;
    bool is_corner = false;
    bool has_courtyard = false;
    std::vector<Vec3f> polygon; // Optional exact world-space CCW parcel polygon
};

struct StreetProp {
    std::string kind; // "bench", "streetlamp", "trash_bin", "bus_stop"
    Vec3f world_pos{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;
};

struct WaterfrontPier {
    Vec3f start{0.0f, 0.0f, 0.0f};
    Vec3f end{0.0f, 0.0f, 0.0f};
    float width_m = 5.0f;
    bool has_lighthouse = false;
};

struct AgriculturalField {
    uint32_t id = 0;
    std::vector<Vec3f> polygon;
    Vec3f centroid{0.0f, 0.0f, 0.0f};
    uint8_t crop_type = 0; // 0=GoldenWheat, 1=PloughedEarth, 2=GreenPasture, 3=TerracedVineyard, 4=Orchard
    float row_yaw_rad = 0.0f;
    bool is_vineyard = false;
};

struct PowerPylon {
    Vec3f pos{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;
    float height_m = 22.0f;
};

struct WaterfallFeature {
    Vec3f top_pos{0.0f, 0.0f, 0.0f};
    Vec3f bottom_pos{0.0f, 0.0f, 0.0f};
    float width_m = 8.0f;
    float drop_m = 10.0f;
};

struct CityLayout {
    std::vector<UrbanDistrict> districts;
    std::vector<CityBlock> blocks;
    std::vector<CityParcel> parcels;
    std::vector<BuildingSpec> buildings;
    std::vector<StreetProp> street_props;
    std::vector<WaterfrontPier> waterfront_piers;
    std::vector<AgriculturalField> agricultural_fields;
    std::vector<PowerPylon> power_pylons;
    std::vector<WaterfallFeature> waterfalls;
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

    // Advanced 3D Voronoi / Material Fracture geometry (local piece space, centered at COM)
    std::vector<Vec3f> local_positions;
    std::vector<Vec3f> local_normals;
    std::vector<Vec2f> local_uvs;
    std::vector<Vec3f> local_colors; // Distinguishes exterior facade vs rough fractured interior core
    std::vector<uint32_t> local_indices;
    std::vector<uint8_t> tri_is_interior; // 1 = newly cut fracture plane, 0 = original exterior surface
    std::vector<Vec3f> convex_hull_points; // Ready for UE5 Chaos Geometry Collection & CyPhys hulls

    // Hierarchical dynamic fracture state
    uint32_t cluster_id = 0;
    uint32_t fracture_level = 1; // 1 = primary Voronoi chunk, 2 = secondary impact-shattered shard
    int32_t dynamic_release_frame = 0; // Frame when piece broke free (>0 = mid-sim impact re-fracture)
    bool has_rebar = false;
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

    // Advanced fracture telemetry
    std::string fracture_pattern = "voronoi_concrete";
    uint32_t impact_refracture_events = 0;
    uint32_t interior_cut_triangles = 0;
    uint32_t rebar_bar_count = 0;

    bool empty() const { return pieces.empty(); }
    std::size_t broken_constraint_count() const;
};

} // namespace sx
