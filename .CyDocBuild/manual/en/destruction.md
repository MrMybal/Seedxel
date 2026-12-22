---
id: destruction
title: Destroy buildings
description: Choose where and when a building breaks, then export the collapse.
section: User guide
parent: studio
order: 5
revision: 1
---

## Break one building {#blast}

1. Load a city graph. Add **Physics → physics.fracture_and_destroy** after the last city node and connect it.
2. Set **Target Building Index**. The node replaces that building with its own walls, floors, stairs, partitions, windows and furniture, in their own materials.
3. Set **Impact Point** to `relative`. **Impact X**, **Y** and **Z** then run from 0 to 1 along the width, the height and the depth of the building; Z = 1 is the street side.
4. Cook. Frame 0 is the building at rest. The other frames follow at 60 per second.

The rubble lands on your terrain. Connect a second node to destroy another building: the first ruins stay.

## Choose the cause {#events}

**Event** sets what happens. **Event Magnitude** changes unit with it.

- `blast` and `impact` push pieces away with **Blast Impulse**. An impact can follow a direction.
- `collapse` removes the bearing walls of one storey inside **Event Radius**, like a demolition.
- `earthquake` shakes the building. The magnitude is the peak acceleration in g.
- `fire` spreads from the event and weakens what it burns. Time is accelerated to fit the simulation.
- `flood` pushes the lower storeys. The magnitude is the depth of water in metres.

Add timed events in **More Events (JSON)**. This one fires a second charge half a second later:

```json
[{"kind": "blast", "relative": [0.5, 0.1, 1.0], "radius_m": 8, "magnitude": 200000, "time_s": 0.5}]
```

## Control the collapse {#collapse}

When a wall goes, its load moves to the neighbours. Overloaded joints fail a few frames later. Lower **Safety Factor** for a fragile building, or set **Progressive Collapse** to 0 to keep only the direct damage. **Neighbour Radius** includes the buildings next door.

Read the result in the metadata: `loose_pieces`, `released_by_overload` and `remaining_height_m`. If `refractures_refused` is not 0, raise **Max Re-Fractures** to let more falling pieces split.

## Fell trees {#trees}

Add `physics.topple_trees` after a vegetation node. A `storm` lays trees down along the wind; a `blast` pushes them away from the explosions of the destruction node before it.

## Add dust and smoke {#dust}

Add `physics.destruction_dust` after the destruction. Dust rises where pieces hit something and where charges explode; fires give smoke. Set **Output File Prefix** to write one volume-texture atlas per image, plus a JSON file with the grid size and position. The viewport draws no translucent volumes. Set **Preview Time** to see the outline of one instant as a solid surface, then set it back to -1 before exporting the mesh.

## Export the animation {#export}

`physics.export_destruction_anim` writes an animated USD file and a vertex animation texture pack for Unreal Engine.
