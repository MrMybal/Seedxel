---
id: city
title: Build a city and a forest
description: Lay out streets, furnish buildings and grow a forest around them.
section: User guide
parent: studio
order: 3
revision: 3
---

## Lay out the streets {#streets}

1. Chain **roads.generate_network**, **roads.grade_terrain** and **roads.generate_intersections** after your terrain.
2. Set **Drive Side** to `right` or `left`. Crossings of large roads get traffic lights, smaller ones get stop or yield signs, and roundabouts give way to the ring.
3. Add **roads.to_mesh** to see crosswalks and stop lines.

To add a street by hand, use `edit.draw_road_spline`. It joins the roads it crosses and spans water with a bridge.

## Grow the buildings {#buildings}

Connect **city.generate_buildings** after the graded terrain. Districts decide the density, the wealth and the period of the facades.

- **Year** shows the city at a past date. A later year keeps every building of an earlier one.
- **Max Lot Slope** leaves steep lots empty. **Level Lots** cuts the ground to each front door and adds retaining walls.
- **Basements**, **Attics** and **Parking Lots** switch those parts on or off.

Paint `Commercial`, `Historic` or another zone with `edit.paint_zone_mask` before this node to choose where districts go. The `Density` strokes make them denser.

## Walk inside {#interiors}

Every building has rooms, doors, stairs and furniture. Large plans are split into apartments or offices, and tall buildings get lifts. Add **nav.build_city_graph** to make every room reachable from the street for characters.

**city.to_mesh** draws the interiors too. Above **Max Triangles**, it leaves out the furniture, then the floor finishes, then the interiors. The metadata `city_mesh_left_out` names what is missing. Set the limit to 0 to keep everything.

## Grow a forest {#forest}

Add **foliage.forest** after the roads or the buildings. **Years** sets the age of the forest: pioneer birches and pines come first, oaks and maples later. The mix depends on altitude, slope and moisture. **Storms** and **Dead Wood** leave snags, fallen logs and stumps. **Walking Trails** draws paths from the roads.

In the terrain preview, use the colours to tell species apart. Compare two values of **Years** with the same seed. Shrubs, rocks and dead wood also appear in the preview.

For a lighter cover without this history, use **foliage.ecosystem**. On maps larger in area than a 1,024 m square, **Scale With Area** increases the number of candidate points. Turn it off to keep the same candidate budget as the map grows.
