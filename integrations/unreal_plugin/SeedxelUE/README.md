# SeedxelUE — Standalone MIT Plugin for Unreal Engine 5.5+

- **License:** MIT (completely independent of Seedxel's GPL-3.0-or-later application code — zero GPL headers or libraries linked).
- **Target:** Unreal Engine 5.5 and later. Uses the engine's Interchange plugin, which is enabled by default.

## Installation

1. Copy `integrations/unreal_plugin/SeedxelUE/` into `<YourUE5Project>/Plugins/SeedxelUE/`.
2. Regenerate project files and build your UE5 project.

## Live Link

1. In Seedxel Studio, start the server with the `Live-Link UE5` button.
2. In the Unreal editor console, run `Seedxel.LiveLink.Connect` (optional arguments: port, `47821` by default, and host).

The first `ASeedxelWorldActor` of the level, spawned if there is none, then follows the scene: each update that Studio sends is imported and replaces the previous one on the actor. `Seedxel.LiveLink.Disconnect` ends the connection. Blueprints and Python can do the same with `USeedxelLiveLinkClient`: `Connect`, then `StartAutoSync`, or `PollUpdates` to choose when the import runs.

- An update that names a world package is imported as described below; otherwise its `.glb` becomes one static mesh with its materials, and its repeated plants and props become instances. Assign a mesh by prototype name in `PieceMeshMap` to use your own.
- Imported assets go to `/Game/SeedxelLive/<actor>`. The next import for this actor deletes them: move the ones to keep to another folder.
- The import blocks the editor while it runs (a few seconds for a city). When several updates are waiting, only the latest is imported.

## World packages

1. Export a package from Seedxel (`seedxel-cli export-ue5 ...` or `game.export_ue5_package` node).
2. Place an `ASeedxelWorldActor` in your level, point `WorldPackageDir` to the package folder and run `USeedxelPackageImporter::ImportPackageToActor`.

- **Instances** (foliage, modular kit, street furniture) use HISM components grouped by cell and prototype, tagged by layer, with per-layer cull distances. A prototype uses the mesh that `PieceMeshMap` gives for its name, otherwise the `.glb` that the package holds for it. The summary lists the prototypes that have neither, as they stay invisible.
- **Collision** uses simplified building boxes.
- **Navigation** populates the actor's smart object points from the navigation JSON.

The importer replaces previously generated components on the actor. Landscape, building placements and optional PCG descriptions are separate data for project-specific integration.

## Other tools

- **Out-of-process recook** (`RecookOutOfProcess`) runs `seedxel-cli cook` with the actor's `GraphFilePath` and returns the process log. The graph writes the package itself: the `output_dir` of its `game.export_ue5_package` node must be the actor's `WorldPackageDir`.
- **GLB inspector** (`USeedxelPackageImporter::InspectMultiMaterialGLB`) lists the material slots of a Seedxel `.glb`.
- **Asset extraction:** `UnrealEditor-Cmd.exe MyProject.uproject -run=SeedxelExtractAsset -Asset=/Game/Props/SM_Wall.SM_Wall -Out=C:/cache/SM_Wall.obj` writes a static mesh, with its normals and UVs, as an OBJ that Seedxel imports.
