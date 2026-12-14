# SeedxelUE — Standalone MIT Plugin for Unreal Engine 5.5+

- **License:** MIT (completely independent of Seedxel's GPL-3.0-or-later application code — zero GPL headers or libraries linked).
- **Target:** Unreal Engine 5.5, 5.6+ (Windows & Linux).

## Installation

1. Copy `integrations/unreal_plugin/SeedxelUE/` into `<YourUE5Project>/Plugins/SeedxelUE/`.
2. Regenerate project files and build your UE5 project.
3. Export a world package from Seedxel (`seedxel-cli export-ue5 ...` or `game.export_ue5_package` node).
4. Place an `ASeedxelWorldActor` in your level, point `WorldPackageDir` to the exported package folder, map your Nanite/Modular StaticMeshes in `PieceMeshMap`, and run `USeedxelPackageImporter::ImportPackageToActor`.

## Key Features

- **Out-of-process recook** runs `seedxel-cli cook` with the actor’s `GraphFilePath` and returns the process log.
- **Foliage** uses HISM components grouped by cell and prototype, with canopy and near tags and per-layer cull distances.
- **Collision** uses simplified building boxes.
- **Navigation** populates the actor’s smart object points from the navigation JSON.
- **Multi-Material PBR GLB Inspector** (`USeedxelPackageImporter::InspectMultiMaterialGLB`) inspects Seedxel's 13-slot embedded-texture PBR `.glb` scenes for UE 5.5+ Interchange import.
- **Real-Time Live-Link (`USeedxelLiveLinkClient`)** connects over localhost TCP/JSON (`127.0.0.1:47821`) to Seedxel Studio (`Live-Link UE5` button) and automatically syncs scene updates in the editor.

The importer replaces previously generated components on the actor. Landscape, building placements and optional PCG descriptions are separate data for project-specific integration.
