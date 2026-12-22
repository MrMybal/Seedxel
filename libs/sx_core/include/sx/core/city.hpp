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
    Hallway = 10,     // Private entrance hall of one apartment
    Elevator = 11,
    Basement = 12,
    Attic = 13,
    DiningRoom = 14,
    MeetingRoom = 15,
    Restroom = 16,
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
    int32_t apartment_id = -1;  // Rooms of one dwelling or office unit share an id; -1 = common parts
    // Free standing spot in the building frame (y = 0 on the floor of the room). Once half a metre inside any door of
    // the room, a straight walk to this point crosses neither furniture nor a stair flight.
    Vec3f nav_point{0.0f, 0.0f, 0.0f};
    std::string floor_finish = "concrete"; // "parquet", "tiles", "carpet", "stone", "vinyl", "wood", "concrete"
    std::string wall_finish = "plaster";   // "plaster", "wallpaper", "tiles", "brick", "concrete"

    float area_m2() const { return (max_x - min_x) * (max_z - min_z); }
    Vec3f local_center(float floor_y) const {
        return {(min_x + max_x) * 0.5f, floor_y, (min_z + max_z) * 0.5f};
    }
};

// An opening between two connected rooms of one floor (or between a room and the outside).
struct DoorSpec {
    uint32_t room_a = 0;
    uint32_t room_b = 0;              // Equal to room_a for a door that leads outside
    uint32_t floor_index = 0;
    Vec3f local_pos{0.0f, 0.0f, 0.0f}; // Middle of the threshold, building frame
    bool along_x = true;              // The wall it pierces runs along local X (false: along local Z)
    float width_m = 0.9f;
    float height_m = 2.1f;
    bool is_exterior = false;
};

// One storey of stairs, or a lift shaft, in the building frame. The slab above it is open over this rectangle.
struct VerticalCoreSpec {
    uint32_t from_floor = 0; // FloorPlan::floor_index of the lower level
    bool is_elevator = false;
    float min_x = 0.0f;
    float max_x = 0.0f;
    float min_z = 0.0f;
    float max_z = 0.0f;
    uint32_t step_count = 0;
};

enum class StructuralKind : uint8_t {
    ExteriorWall = 0,
    LoadBearingWall = 1,
    Partition = 2,
    FloorSlab = 3,
    RoofSlab = 4,
    Column = 5,
    Glazing = 6,
    Stair = 7,
    Furniture = 8,
};

// Half space that cuts a StructuralElement.
struct ClipPlane {
    Vec3f normal{0.0f, 1.0f, 0.0f};
    float distance = 0.0f; // Keeps dot(normal, p) <= distance
};

// One convex solid of a building, a box with optional cuts: the common ground between the city generator (which knows the walls) and the
// destruction simulator (which breaks them).
struct StructuralElement {
    StructuralKind kind = StructuralKind::ExteriorWall;
    std::string material = "concrete";   // "concrete", "brick", "wood", "glass"
    uint32_t floor_index = 0;
    Vec3f world_center{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;                // Same convention as BuildingSpec::yaw_rad
    Vec3f half_extents{0.5f, 0.5f, 0.5f}; // Along local X, Y, Z
    bool load_bearing = false;
    uint32_t group_id = 0;               // Elements of one module (a pierced bay, a stair flight, a piece of furniture) share it; unique per building
    std::vector<ClipPlane> clip_planes;  // Optional cuts of the box, in the frame of the element (relative to world_center, before yaw)
};

struct FloorPlan {
    // 0 = ground floor, BuildingSpec::floors = attic. The k-th basement level (0 = just under the ground floor) has
    // index floors + (has_attic ? 1 : 0) + k, so only elevation_y gives the height of a level.
    uint32_t floor_index = 0;
    float elevation_y = 0.0f; // World height of the walking surface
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
    // Wall modules only: how much shorter the inner face is than the outer one at the local -X / +X end, so that two
    // walls meet along the bisector of their corner (negative at an inner corner).
    float miter_start_m = 0.0f;
    float miter_end_m = 0.0f;
};

struct LocalRect {
    float min_x = 0.0f;
    float max_x = 0.0f;
    float min_z = 0.0f;
    float max_z = 0.0f;
};

// Storeys that share one outline.
struct BuildingTier {
    uint32_t first_floor = 0;
    uint32_t floor_count = 1;
    std::vector<Vec3f> outline;    // Outer face of the walls, building frame (XZ), counter-clockwise, y = 0
    std::vector<LocalRect> parts;  // Street wing first, then the rear wings; empty for polygonal outlines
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
    std::vector<DoorSpec> interior_doors;
    std::vector<VerticalCoreSpec> vertical_cores;
    uint32_t basement_floors = 0;   // Below the ground floor; their FloorPlan has a negative elevation_y
    bool has_attic = false;
    uint32_t construction_year = 0; // 0 = unknown
    float wealth = 0.5f;            // 0..1, drives furniture and finish
    std::string facade_material = "concrete"; // "concrete", "brick", "wood", "glass"
    // Replaced by the pieces of a DestructionScene: every mesh builder, renderer, exporter and collider skips it.
    // Its data stays in place so building ids and indices remain valid.
    bool is_destroyed = false;
    std::vector<BuildingTier> tiers; // Bottom to top, real outline of every storey (L, U, stepped, round, polygonal)
    int32_t corner_vertex = -1;      // Vertex of tiers[0].outline that stands at a street corner, -1 = none

    Vec3f local_to_world(const Vec3f& local) const;
    // Extent, in the building's local XZ frame, of everything the building occupies on the ground: the outline of its
    // lowest tier, else the exact footprint polygon, else the width x depth rectangle (L and U wings lie inside it).
    void local_footprint_bounds(float& min_x, float& max_x, float& min_z, float& max_z) const;
};

// Convex solids making up the building (foundation, walls split around their openings, slabs, partitions, stairs,
// glazing, roof, furniture when requested), in world space. city.to_mesh draws exactly these solids; see
// building_geometry.hpp for their vertices, volume and triangles.
std::vector<StructuralElement> build_structural_elements(const BuildingSpec& building, bool include_furniture = false);

struct UrbanDistrict {
    uint32_t id = 0;
    BuildingZone zone = BuildingZone::Residential;
    Vec3f center{0.0f, 0.0f, 0.0f};
    float radius_m = 120.0f;
    std::string name;
    float density = 1.0f;         // 1 = usual height and lot occupation of the zone
    float wealth = 0.5f;          // 0..1
    uint32_t founded_year = 1900; // First buildings of the district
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

// Open-air car park: a flat paved rectangle, rows of stalls along local X on both sides of the aisles.
struct ParkingLot {
    uint32_t id = 0;
    uint32_t block_id = 0;
    Vec3f center{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f; // Same convention as BuildingSpec::yaw_rad
    float width_m = 24.0f;
    float depth_m = 16.0f;
    uint32_t stall_count = 0;
};

// Narrow lane that cuts a large city block.
struct CityAlley {
    uint32_t id = 0;
    uint32_t block_id = 0;
    float width_m = 5.0f;
    std::vector<Vec3f> samples; // Centre line, on the ground
};

// Wall holding the ground where the level platform of a building meets a steeper slope.
struct RetainingWall {
    uint32_t building_id = 0;
    Vec3f start{0.0f, 0.0f, 0.0f}; // y = top of the wall
    Vec3f end{0.0f, 0.0f, 0.0f};
    float bottom_y = 0.0f;
    float thickness_m = 0.4f;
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
    std::vector<ParkingLot> parking_lots;
    std::vector<CityAlley> alleys;
    std::vector<RetainingWall> retaining_walls;
    uint32_t year = 0; // Date the layout shows, 0 = fully grown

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
    int32_t building_index = -1;        // Index into CityLayout::buildings, -1 = not a city building
    uint32_t event_index = 0;           // DestructionScene::events entry that released the piece
    StructuralKind structural_kind = StructuralKind::ExteriorWall;
    float char_amount = 0.0f;           // 0..1, burnt
    Vec3f exterior_color{-1.0f, -1.0f, -1.0f}; // Of the original faces; negative = default of the material
};

// One cause of damage. Several can act on one scene, each at its own time.
struct DestructionEvent {
    std::string kind = "blast"; // "blast", "collapse", "earthquake", "fire", "flood", "impact"
    Vec3f position{0.0f, 0.0f, 0.0f};
    float radius_m = 0.0f;
    float magnitude = 0.0f;
    uint32_t start_frame = 0;
    Vec3f direction{0.0f, 0.0f, 0.0f}; // Push of an "impact" or flow of a "flood"; zero = away from `position`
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
    std::vector<DestructionEvent> events;
    std::vector<uint32_t> destroyed_buildings; // Indices into CityLayout::buildings (their is_destroyed is set)

    // Advanced fracture telemetry
    std::string fracture_pattern = "voronoi_concrete";
    uint32_t impact_refracture_events = 0;
    uint32_t interior_cut_triangles = 0;
    uint32_t rebar_bar_count = 0;

    bool empty() const { return pieces.empty(); }
    std::size_t broken_constraint_count() const;
};

} // namespace sx
