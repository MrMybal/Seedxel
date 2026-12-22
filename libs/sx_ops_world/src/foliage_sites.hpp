#pragma once

#include "sx/core/city.hpp"
#include "sx/core/geometry.hpp"
#include "sx/core/world.hpp"
#include "sx/graph/graph.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sx::ops::foliage {

// Discs of one vegetation stratum on a uniform grid over the world.
class StratumGrid {
public:
    StratumGrid(float world_x, float world_z, float typical_radius);

    void insert(float x, float z, float radius);
    // True when a stored disc e satisfies: distance < radius + e.radius * other_factor.
    bool has_conflict(float x, float z, float radius, float other_factor) const;
    bool any_within(float x, float z, float distance) const;

    // Calls fn(index, distance) for the discs whose centre is closer than `distance`, in a fixed order.
    template <typename Fn>
    void for_each_within(float x, float z, float distance, Fn&& fn) const {
        visit(x, z, distance, [&](uint32_t i, float d2) {
            if (d2 < distance * distance) fn(i, std::sqrt(d2));
            return false;
        });
    }

    float max_radius() const { return max_radius_; }

private:
    struct Entry {
        float x, z, radius;
        uint32_t next;
    };
    static constexpr uint32_t kNone = 0xFFFFFFFFu;

    template <typename Fn>
    bool visit(float x, float z, float reach, Fn&& stop_when) const {
        const int32_t x0 = coord(x - reach, nx_), x1 = coord(x + reach, nx_);
        const int32_t z0 = coord(z - reach, nz_), z1 = coord(z + reach, nz_);
        for (int32_t cz = z0; cz <= z1; ++cz) {
            for (int32_t cx = x0; cx <= x1; ++cx) {
                for (uint32_t i = heads_[static_cast<std::size_t>(cz) * static_cast<std::size_t>(nx_) + static_cast<std::size_t>(cx)]; i != kNone; i = entries_[i].next) {
                    const float dx = x - entries_[i].x, dz = z - entries_[i].z;
                    if (stop_when(i, dx * dx + dz * dz)) return true;
                }
            }
        }
        return false;
    }

    int32_t coord(float v, int32_t count) const;

    float inv_cell_ = 1.0f;
    int32_t nx_ = 1, nz_ = 1;
    float max_radius_ = 0.0f;
    std::vector<uint32_t> heads_;
    std::vector<Entry> entries_;
};

struct Clearance {
    float road_m = 0.0f;     // Outside the sidewalk
    float trail_m = 0.0f;    // Outside a Path edge
    float building_m = 0.0f; // Outside the footprint
    float water_m = 0.0f;    // Outside the shore
};

// Everything a plant needs to know about the ground, resolved once per cook. Queries are const and thread-safe.
class SiteMap {
public:
    // Returns false and sets res.error when the heightfield cannot be used.
    bool init(const GeometryContainer& in, const CurveNetwork* curves, const char* op_name, const graph::EvalContext& ctx,
              graph::OpResult& res, const Clearance& largest);

    // Exact distances to the road curves and building footprints, plus the masks of the heightfield.
    bool is_free(float x, float z, const Clearance& c) const;

    float height(float x, float z) const;
    // Slope is normalised: 0 = flat, 1 = vertical.
    Vec3f normal(float x, float z, float& out_slope) const;
    float mask(const FloatColumnPtr& layer, float x, float z, float fallback) const {
        return layer ? (*layer)[cell(x, z)] : fallback;
    }

    const Heightfield& hf() const { return *hf_; }
    float world_x() const { return world_x_; }
    float world_z() const { return world_z_; }

    FloatColumnPtr slope, flow, road_mask, road_dist, building_mask, water_mask, water_depth, urban_mask, park_mask, talus_mask,
        moisture, temperature, crop_mask;

private:
    struct Obstacle {
        Vec3f a, b;             // Road segment
        float half_width = 0.0f;
        bool is_trail = false;
        bool is_water = false;
        int32_t building = -1;  // Index into footprints_, or -1 for a segment
    };

    std::size_t cell(float x, float z) const;
    bool is_wet(float x, float z) const;

    std::shared_ptr<const Heightfield> hf_;
    FloatColumnPtr heights_;
    float world_x_ = 1.0f, world_z_ = 1.0f;
    bool has_road_curves_ = false;
    std::vector<Obstacle> obstacles_;
    std::vector<std::vector<Vec3f>> footprints_;
    float bucket_m_ = 32.0f;
    int32_t bx_ = 1, bz_ = 1;
    std::vector<uint32_t> bucket_start_;
    std::vector<uint32_t> bucket_items_;
};

// Instances of upstream operators that are not vegetation (building kit pieces, street furniture) are kept: they are
// appended after the plants, with their prototype ids remapped.
void append_non_foliage(const InstanceSet& upstream, InstanceSet& out);

// Point cloud view of an InstanceSet, for generic point operators and the spreadsheet.
std::shared_ptr<PointCloud> mirror_points(const InstanceSet& set);

struct TreeMeshKey {
    std::string species;
    float height_m = 10.0f;
    float crown_radius_m = 3.0f;
    uint32_t seed = 1;
    bool dead = false;
    bool stump = false;
};
// build_tree_mesh() results are kept for the life of the process: the same prototypes come back at every cook.
std::vector<std::shared_ptr<const PolyMesh>> tree_meshes(const std::vector<TreeMeshKey>& keys);
std::shared_ptr<const PolyMesh> rock_mesh();
std::shared_ptr<const PolyMesh> grass_mesh();

struct ScatterSettings {
    uint32_t seed = 777;
    std::size_t shrub_candidates = 0;
    std::size_t ground_candidates = 0;
    Clearance clearance; // Of the canopy; shrubs and ground cover use a fraction of it
    float tree_radius = 6.5f;
    float shrub_max_height = 1.0e6f;
    float max_tree_slope = 1.0f / 3.0f; // Normalised
    bool avoid_crops = false;
};

// Strata 1 and 2 (prototypes 2 = shrub, 3 = grass, 4 = rock of `out`) around an existing canopy.
void scatter_undergrowth(const SiteMap& site, const StratumGrid& canopy, const ScatterSettings& settings, InstanceSet& out);

// Candidate count for the world: the reference count applies to 1024 x 1024 m, larger worlds get proportionally more.
std::size_t scaled_candidates(std::size_t reference, const SiteMap& site, bool scale_with_area, float density, std::size_t cap);

void register_forest_operator(graph::OperatorRegistry& registry);

} // namespace sx::ops::foliage
