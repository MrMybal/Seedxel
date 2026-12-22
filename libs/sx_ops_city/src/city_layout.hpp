#pragma once

#include "sx/core/building_geometry.hpp"
#include "sx/core/world.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace sx::ops {

// Closed face of the street graph. Its polygon follows the centre lines of the streets.
struct BlockPlan {
    CityBlock block;
    // Per edge polygon[i] -> polygon[i + 1]: distance from this straight edge to the inner border of the real street,
    // i.e. half its total width plus how far its curved centre line bows into the block.
    std::vector<float> clearance;
    std::vector<uint8_t> is_alley; // Per edge: a lane created by the subdivision, not a street of the network
};

// Faces of the at-grade street graph, counter-clockwise. Blocks above max_area_m2 are cut in two by an alley until
// every part is below it (or no straight cut exists); the height of the alley samples is left at 0.
std::vector<BlockPlan> extract_city_blocks(const CurveNetwork& net, float max_area_m2, float alley_width_m, std::vector<CityAlley>& alleys);

std::vector<UrbanDistrict> build_urban_districts(const Vec3f& hub, float radius, uint32_t seed);
const UrbanDistrict& classify_district(const std::vector<UrbanDistrict>& districts, float wx, float wz);

float distance_to_polygon_edge_xz(float px, float pz, const std::vector<Vec3f>& poly, std::size_t* nearest_edge = nullptr);

struct Footprint {
    std::vector<Vec3f> ring; // World space, counter-clockwise, convex
    float cx = 0.0f, cz = 0.0f;
    float radius = 0.0f;     // Bounding circle
    uint32_t group = 0;      // Footprints of one non-zero group may touch (lots of one wall-to-wall ring)
};
Footprint make_footprint(std::vector<Vec3f> ring, uint32_t group = 0);

// Uniform grid of footprints, for overlap tests against thousands of buildings.
class FootprintGrid {
public:
    static constexpr float kGapM = 0.75f; // Clear distance kept between two footprints
    static constexpr std::size_t kNone = static_cast<std::size_t>(-1);

    std::size_t add(Footprint fp);
    void replace(std::size_t index, Footprint fp);
    // True when `fp` overlaps, or comes closer than kGapM to, a footprint other than `ignore`.
    bool overlaps(const Footprint& fp, std::size_t ignore = kNone) const;

private:
    static constexpr float kCellM = 40.0f;
    std::vector<Footprint> items_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> cells_;

    template <typename Fn> static void for_cells(const Footprint& fp, float pad, Fn&& fn);
};

} // namespace sx::ops
