---
id: overview
title: Your first world
description: Render a district, then save an editable terrain graph.
section: User guide
order: 0
revision: 1
---

Seedxel builds a landscape from a graph of operations. Each node takes data from the previous steps and produces a result such as a heightfield, a set of points or a mesh. Evaluating that graph is called a **cook**.

## Render a district {#start}

Start with a build for your platform and a Vulkan 1.3 driver. Run the examples in a writable folder with the build’s `bin` directory on your PATH. You can also replace `seedxel-cli` with the full path to the executable.

```sh
seedxel-cli gpu-info
seedxel-cli render-3d unified --out town.png --width 1024 --height 768
```

Look for `available` set to `true` in the first result. Open `town.png` and follow the road grid from the houses toward the hills. Trees, water and buildings share the same terrain.

```image
{"id":"district","src":"assets/unified.png","alt":"Perspective view of roads, houses and trees around a lake in the unified world","controls":"minimal"}
```

## Keep an editable version {#save}

```sh
seedxel-cli demo --graph valley.sxg --out terrain.png
```

This creates a **different, smaller graph** for experimenting with terrain. The PNG is a flat preview. The `.sxg` file retains the nodes, links and parameters. Open it in [Studio](doc:studio#graph) or [render its layers](doc:cli#cook) without a window.

## Choose a workflow {#next}

- [Sculpt a valley and inspect its slopes](doc:terrain#brush).
- [Export elevation, roads or a game package](doc:exports#formats).
- [Control a session through MCP](doc:automation#session) or [Python](doc:python#preview).
- [Resolve a missing preview or failed cook](doc:troubleshooting#gpu).
