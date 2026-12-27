---
id: terrain
title: Sculpt and inspect terrain
description: Compare elevation and slope before editing a hillside.
section: User guide
parent: studio
order: 2
revision: 3
---

## Read the layers {#layers}

Open the valley graph and disable **3D Perspective**. Switch **Layer View** from **Height** to **Slope**. Drag the divider below to compare the same pixels. Bright terrain is high in the height view. In the slope view, green means flatter ground and amber marks steeper ground. A bright plateau can still be flat.

```image
{"id":"relief","src":"assets/height.png","compare":"assets/slope.png","labels":["Elevation","Slope"],"alt":"Elevation in grayscale compared with the green and amber slope map of the same valley","controls":"minimal"}
```

Use **Flow** to trace drainage and **Curvature** to separate ridges from hollows. Choose an output after `terrain.masks_gpu` to retain the computed masks.

## Raise a ridge {#brush}

1. In the 2D preview, enable **Artist Sculpt Brush**. Set **Radius** to 0.05 and **Height +m** to 10.
2. Click once on the hillside. Studio creates or extends an `override.paint_mask` node at the output.
3. Inspect **Height** or return to **3D Perspective**. A negative height lowers the ground. Undo with **Ctrl+Z**.

An edit at the output leaves earlier calculations unchanged. If you need rivers to follow your new ridge, place the edit before the hydrology step and cook again.

## Simulate a flood {#flood}

Connect `sim.neural_fluid` to a heightfield. Set **Fluid Scenario** to `dam_break` to simulate a dam failure. Cook twice, changing only **Domain Boundary**.

- With `closed`, the edges retain water. Compare the starting and final volumes in `fluid_initial_volume_m3` and `fluid_total_volume_m3`.
- With `open`, water can leave the map. The metadata field `fluid_boundary_outflow_m3` reports how many cubic metres flowed out.

## Export two adjacent tiles {#tiles}

Save the following as `tiles.json` in a writable directory.

```json
{"tiles_x":2,"tiles_y":1,"tile_resolution":128,"output_dir":"tiles"}
```

From that directory, run `seedxel-cli invoke world.tiled_cook tiles.json`. It uses the demo terrain and writes two EXR files and the manifest `tiles/world_tiles.json`. Check `max_border_seam_error`. A value of zero means the heights match along the shared edge. The solver can widen the margin around each tile for erosion. `effective_halo_cells` gives the actual width in cells.

For your own terrain, call `world.tiled_cook` in the [session that holds your graph](doc:automation#session). The graph needs a `terrain.generate_gpu` source. For each `terrain.remap` node, use a fixed range across all tiles with `input_max` greater than `input_min`.

To try a path with accents, change `output_dir` from `tiles` to `relief/été`. Look for `relief/été/world_tiles.json`. If the export fails, check whether you can create a directory there.

## Inspect winter water {#winter}

Save your graph and load **Graph → Load Hydrology + Winter Biome Demo**. Enable **3D Perspective**. In the console, run `winter` to add a winter layer. Inspect the blue water against the snow and compare with `autumn`.

```image
{"id":"snow","src":"assets/winter.png","alt":"Blue channels and lakes on a snow-covered mountain surface","controls":"minimal"}
```
