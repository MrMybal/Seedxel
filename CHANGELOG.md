# Seedxel changelog

## [Unreleased]

### Added

- Destroy real city buildings: their walls, floors, stairs, windows and furniture break apart, loads move to what still stands, and rubble rests on the terrain. Choose blasts, impacts, storey demolition, earthquakes, fires or floods, with several timed events (`physics.fracture_and_destroy`). Add dust and smoke volumes (`physics.destruction_dust`) and fell trees with a storm or a blast (`physics.topple_trees`).
- Walk through every building: doors, open stairwells, lifts, apartments, offices, basements and attics. Cities have districts, car parks, alleys, retaining walls and a `year`.
- Grow a forest over the years with five species, undergrowth, dead wood and trails (`foliage.forest`). Trees have real meshes with four levels of detail.
- Add crosswalks, stop lines, traffic lights and signs to crossings (`roads.generate_intersections`).
- Import a Live Link scene into the Unreal level as it changes. Undo, redo, disconnect and remove nodes, and read cities and destructions page by page, through MCP and Python.

- See inside buildings with a section height, and bend trees with the wind, in Studio and `graph.render_3d_view`.
- Paint districts and terrain, draw roads and replay a destruction frame by frame from Studio.

### Changed

- Studio stays responsive while a graph is evaluated, and asks before closing unsaved work.
- Scene exports store each plant and prop once and place it with ordinary glTF nodes. Unreal shows them as instances.
- The native renderer groups repeated plants and props, and frees GPU memory when a scene is rebuilt.
- `foliage.ecosystem` scales the number of plants with the size of the map. Turn off `scale_with_area` for the previous density.
- `city.to_mesh` draws interiors and leaves out details above `max_triangles`.
- A graph can only run the scripts shipped with Seedxel and a Python registered on the machine. Set `SEEDXEL_SCRIPT_DIRS` and `SEEDXEL_PYTHON` to allow others.
- Mesh import reads `.glb` but no longer `.gltf`.

### Fixed

- Unknown node parameters, ports, zones, modes and building rules give an error instead of being ignored.
- Exports deleted from disk are written again, files are replaced only once complete, and paths with accents work.
- Damaged GLB, USDA, OBJ, EXR and FBX files give an error instead of crashing.
- Hand-drawn roads bridge water and join the network. Vegetation stays off roads, buildings and water.
- Ruins keep the wall, roof and floor colors of the intact building.
- Seedxel no longer crashes on exit when it is used from a global object on Linux.
- Shaders compile with the Slang version that the build downloads.
- Windows builds with a non-English compiler track header changes again.

## [0.1.0] - 2026-12-14
<!-- cyinstaller: severity=optional -->

### Added

- Build terrain, roads, cities and vegetation with the procedural graph editor.
- Render scenes, generate PBR textures and export to Unreal Engine with Live Link.
- Use the same graph operations through MCP and the Python SDK.
- Install Seedxel with CyInstaller or extract a portable copy. Open the bilingual manual from Studio.
