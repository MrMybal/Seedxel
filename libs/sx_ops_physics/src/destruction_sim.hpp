#pragma once

#include "rigid_world.hpp"

#include <limits>
#include <string>
#include <vector>

namespace sx::ops::detail {

struct FractureSettings {
    std::string material = "concrete";   // Shells, meshes and buildings when own_materials is false
    bool own_materials = true;           // Every element of a building keeps its own material
    bool real_structure = true;          // Buildings: their walls, slabs and glazing instead of a hollow shell
    bool include_furniture = true;
    uint32_t target_pieces = 110;
    double interior_noise_m = -1.0;      // Negative = default of each material
    bool rebar = true;
    float glue_strength_n = 45000.0f;
    uint32_t seed = 0;
};

// One target: a building, a mesh or the placeholder.
struct Structure {
    int32_t building_index = -1;
    Vec3f base_center{0, 0, 0};      // World position of the ground centre
    Vec3f size{12.0f, 12.0f, 10.0f}; // Local X, height, local Z
    float yaw_rad = 0.0f;
    float foundation_depth = 0.0f;
    float floor_height = 3.2f;

    Vec3f to_local(const Vec3f& world) const;
    Vec3f to_world(const Vec3f& local) const;
    Vec3f center() const { return {base_center.x, base_center.y + size.y * 0.5f, base_center.z}; }
};

// Bonded pieces of one or several structures, indexed by piece.
struct Assembly {
    std::vector<FracturePiece> pieces;
    std::vector<ConvexPoly3D> polys;       // Collision solid, relative to the rest centre of mass
    std::vector<uint8_t> can_split;        // The render mesh is exactly `polys`
    std::vector<uint32_t> structure_of;
    std::vector<PieceMeshStats> mesh_stats;
    std::vector<BreakableConstraint> constraints;
    std::vector<float> contact_area_m2;    // Per constraint
    std::vector<Structure> structures;
    std::string source, volume, error;     // Non-empty error: nothing was built
};

// Adds structure targets. The events (world space) decide where the material is broken finely.
void add_shell(Assembly& out, const Structure& s, const FractureSettings& cfg, const std::vector<DestructionEvent>& events);
void add_building(Assembly& out, const BuildingSpec& b, int32_t index, const FractureSettings& cfg,
                  const std::vector<DestructionEvent>& events);
void add_mesh(Assembly& out, const PolyMesh& mesh, const FractureSettings& cfg, const std::vector<DestructionEvent>& events);
Structure structure_of_building(const BuildingSpec& b, int32_t index);

struct SimulationSettings {
    uint32_t seed = 0;
    uint32_t frames = 90;
    bool rebar = true;
    double interior_noise_m = -1.0;
    bool refracture = true;
    float refracture_dv = 2.8f;
    uint32_t max_refractures = 64;
    bool progressive_collapse = true;
    float safety_factor = 2.5f;       // Load margin of the undamaged structure
    float fire_spread_mps = 1.5f;
};

struct SimulationReport {
    std::shared_ptr<DestructionScene> scene;
    uint32_t released_by_blast = 0;
    uint32_t released_by_overload = 0; // Progressive collapse
    uint32_t refractures_refused = 0;  // Impacts ignored once max_refractures was reached
    uint32_t burnt_pieces = 0;
};

SimulationReport simulate(Assembly assembly, std::vector<DestructionEvent> events, const Ground& ground,
                          const SimulationSettings& cfg);

// Pieces at their final pose plus the loose rubble.
std::shared_ptr<PolyMesh> bake_ruins(const DestructionScene& scene, uint32_t seed, const std::string& material_name);

// `b` appended to `a`, which may be null. Missing attributes get neutral values.
std::shared_ptr<const PolyMesh> merge_meshes(const std::shared_ptr<const PolyMesh>& a, const std::shared_ptr<const PolyMesh>& b);

} // namespace sx::ops::detail
