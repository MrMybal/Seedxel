---
id: exports
title: Export a scene
description: Choose a terrain format or prepare a folder for Unreal Engine.
section: User guide
parent: cli
order: 4
revision: 3
---

## Choose the data to keep {#formats}

```sh
seedxel-cli demo --out terrain.png --exr height.exr --glb ground.glb
seedxel-cli world-demo --out world.png --roads-glb roads.glb
seedxel-cli city-demo --out city.png --city-glb city.glb --ruins-glb ruins.glb
```

- **PNG** records an image for review. Choose [render-3d](doc:cli#camera) for a perspective shot.
- **EXR** preserves the height layer as 32-bit floating-point samples. Use it when the receiving tool needs elevation values.
- **GLB** carries geometry. The first command triangulates the terrain. The road and city options write separate meshes for those features.

For an existing terrain graph, use `seedxel-cli cook valley.sxg --exr valley.exr --glb valley.glb`. In Studio the **Graph** export commands use fixed filenames in the working directory. Move a previous export before repeating it.

## Export the full scene as GLB {#scene}

To keep buildings, roads and vegetation together, click **Export GLB** in Studio’s 3D viewport. It writes `seedxel_studio_scene.glb`. Use **Graph → Export GLB 2.0** for the terrain alone in `seedxel_terrain.glb`.

On the command line, add `--export-glb` to the render. Replace `unified` with the path to a `.sxg` graph to export your own scene.

```sh
seedxel-cli render-3d unified --out town.png --width 1024 --height 768 --export-glb town.glb
```

Copies of a plant or prop share a single mesh. Each glTF node places one copy in the scene. To check materials and embedded images, use [`io.inspect_scene_glb`](doc:automation#live).

## Send the city demo to Unreal {#unreal}

```sh
seedxel-cli export-ue5 --out-dir district --pcg-dir scatter
```

This command builds the city demo internally. Keep `district/seedxel_world.sxworld.json` together with its subdirectories. Omit `--pcg-dir` if you do not need the separate PCG description. For a custom graph, connect `game.segment_world` to `game.export_ue5_package` and set `output_dir`.

1. Copy the separate **SeedxelUE** plugin to your Unreal 5.5 project’s `Plugins` folder. Regenerate project files and build the editor.
2. Place an `ASeedxelWorldActor` and set `WorldPackageDir` to the district folder. To override a prototype’s packaged GLB, assign a static mesh by name in `PieceMeshMap`. A prototype with neither mesh stays invisible.
3. Call `USeedxelPackageImporter::ImportPackageToActor`. Check the returned counts for colliders, foliage instances and smart objects. Reimporting clears the actor’s generated components.

The importer reads selected package data. Building descriptions, landscape files and PCG descriptions may require further setup in your project.

## Follow changes with Live Link {#live}

Click **Live-Link UE5** in Studio and run `Seedxel.LiveLink.Connect` in the Unreal editor console. The first `ASeedxelWorldActor` in the level receives the updates. The plugin creates one if needed. Importing a city can block the editor for a few seconds. Run `Seedxel.LiveLink.Disconnect` to stop syncing.

**Move any assets you want to keep out of `/Game/SeedxelLive/<actor>` before the next update.** Each import replaces the actor’s generated components and deletes the previous assets in that folder.
