#pragma once

#include "sx/core/building_geometry.hpp"

#include <cstdint>

namespace sx::ops {

struct BuildingSolveReport {
    uint32_t window_conflicts = 0;  // Interior walls that end on a window or a street door
    uint32_t dropped_rooms = 0;     // Leftover spaces too small to get a door; walled off, not listed as rooms
};

// Width of a facade bay for a structural grid (large grids are split in two bays).
float facade_bay_width(float grid_unit);

// Snaps width and depth to the grid, resolves the shape and fills BuildingSpec::tiers (and footprint_polygon for a
// round tower). An L or U shape that does not fit in the footprint becomes rectangular.
void prepare_building_shell(BuildingSpec& b, float grid_unit);

// Where solve_building will put the street door, just outside the facade. Needs prepare_building_shell().
Vec3f street_door_position(const BuildingSpec& b, float grid_unit);

// Solves the whole building from its shell: facade modules, slabs, core, rooms, doors, stairs, furniture, roof.
// basement_floors and has_attic are requests: the attic is dropped when nobody could stand in it. Only `b` is
// touched, and the result depends only on `b`, `grid_unit` and `seed`.
BuildingSolveReport solve_building(BuildingSpec& b, float grid_unit, uint32_t seed);

// (Re)places the modules driven by has_ground_arcades, has_balconies, has_dormers, has_corner_turret and roof_style.
void dress_building(BuildingSpec& b);

} // namespace sx::ops
