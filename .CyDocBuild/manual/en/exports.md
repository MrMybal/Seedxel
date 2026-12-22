---
id: exports
title: Export a scene
description: Choose a terrain format or prepare a folder for Unreal Engine.
section: User guide
parent: cli
order: 4
revision: 2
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

## Send the city demo to Unreal {#unreal}

```sh
seedxel-cli export-ue5 --out-dir district --pcg-dir scatter
```

This command builds the city demo internally. Keep `district/seedxel_world.sxworld.json` together with its subdirectories. Omit `--pcg-dir` if you do not need the separate PCG description. For a custom graph, connect `game.segment_world` to `game.export_ue5_package` and set `output_dir`.

1. Copy the separate **SeedxelUE** plugin to your Unreal 5.5 project’s `Plugins` folder. Regenerate project files and build the editor.
2. Place an `ASeedxelWorldActor`. Set `WorldPackageDir` to the district folder and assign static meshes by prototype name in `PieceMeshMap`.
3. Call `USeedxelPackageImporter::ImportPackageToActor`. Check the returned counts for colliders, foliage instances and smart objects. Reimporting clears the actor’s generated components.

To follow a scene while you edit it, start Live Link in Studio and run `Seedxel.LiveLink.Connect` in the Unreal editor console. Each update replaces the previous one on the actor. Its assets go to `/Game/SeedxelLive/<actor>`, and the next update deletes them: move the ones to keep to another folder. Importing a city blocks the editor for a few seconds.

The importer reads selected package data. Building descriptions, landscape files and PCG descriptions may require further setup in your project.
