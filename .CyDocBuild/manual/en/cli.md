---
id: cli
title: Render from the command line
description: Cook a saved graph and choose a preview or a perspective render.
section: User guide
order: 3
revision: 1
---

## Reuse a graph {#cook}

Run these commands from the same directory. The first saves a graph. The second reads it again and writes a slope map without changing the saved file.

```sh
seedxel-cli demo --graph valley.sxg --out terrain.png
seedxel-cli cook valley.sxg --preview slope.png --viz 2
```

| `--viz` | Preview | What to look for |
| --- | --- | --- |
| 0 | Shaded | Overall shape |
| 1 | Height | Low and high ground |
| 2 | Slope | Flat sites and cliffs |
| 3 | Flow | Drainage paths |
| 4 | Curvature | Ridges and hollows |

Use `--out` for `demo` and `--preview` for `cook`. An `.sxa` preset contains a graph plus exposed parameters. The CLI expects a standalone `.sxg` graph. Register presets in C++ with `sx::graph::load_digital_asset` and `sx::graph::register_digital_asset` from `sx/graph/digital_asset.hpp`.

## Choose a camera {#camera}

```sh
seedxel-cli render-3d valley.sxg --out normals.png --mode 1
seedxel-cli render-3d sdf --out arch.png --width 1280 --height 720 --yaw 0.8 --pitch 0.4
```

`--mode` selects lit surfaces (0), normals (1) or depth (2). Angles use radians. Keep the angles and dimensions fixed to compare two graphs. The built-in targets are `world`, `city`, `unified`, `sdf` and `ruins`.

Use [geometry exports](doc:exports#formats) to work with the result in another application.
