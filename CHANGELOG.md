# Seedxel changelog

## [0.2.0] - 2026-12-27
<!-- cyinstaller: severity=optional -->

### Added

- Destroy real city buildings: their walls, floors, stairs, windows and furniture break apart, loads move to what still stands, and rubble rests on the terrain. Choose blasts, impacts, storey demolition, earthquakes, fires or floods, with several timed events (`physics.fracture_and_destroy`). Add dust and smoke volumes (`physics.destruction_dust`) and fell trees with a storm or a blast (`physics.topple_trees`).
- Walk through every building: doors, open stairwells, lifts, apartments, offices, basements and attics. Cities have districts, car parks, alleys, retaining walls and a `year`.
- Grow a forest over the years with five species, undergrowth, dead wood and trails (`foliage.forest`). Trees have real meshes with four levels of detail.
- Add crosswalks, stop lines, traffic lights and signs to crossings (`roads.generate_intersections`).
- Import a Live Link scene into the Unreal level as it changes. Move assets you want to keep out of `/Game/SeedxelLive/<actor>` before the next update replaces them.
- Undo and redo edits, disconnect and remove nodes, and inspect buildings and destruction frames in pages through MCP and Python.
- Choose open or closed map boundaries for shallow water with `sim.neural_fluid`. The simulation reports initial volume, remaining water and outflow in cubic metres.
- See inside buildings with a section height, and bend trees with the wind, in Studio and `graph.render_3d_view`.
- Paint districts and terrain, draw roads and replay a destruction frame by frame from Studio.

### Changed

- Changes to erosion, river routing and object placement can produce different worlds for the same seed. Keep existing exports before recooking older graphs.
- `world.tiled_cook` now requires a `terrain.generate_gpu` source and a fixed input range on each `terrain.remap` node. It reports the actual tile margin in `effective_halo_cells`.
- Studio stays responsive while a graph is evaluated, and asks before closing unsaved work.
- Scene exports store each plant and prop once and place it with ordinary glTF nodes. Unreal shows them as instances.
- The native renderer groups repeated plants and props, and frees GPU memory when a scene is rebuilt.
- `foliage.ecosystem` increases the candidate count on maps larger than 1,024 × 1,024 m. Turn off `scale_with_area` to keep the previous count.
- `city.to_mesh` draws interiors and leaves out details above `max_triangles`.
- `ai.train_external` and `ai.generative_bridge` restrict which worker scripts and interpreters a graph can select. Use `SEEDXEL_SCRIPT_DIRS` and `SEEDXEL_PYTHON` to allow custom paths. The `python.wrangle` node still executes code embedded in a graph.
- Mesh import reads `.glb` but no longer `.gltf`.
- The preview draws every kind of tree, shrub, rock and dead wood of a forest, in the color of its species.
- Terrain generation and previews without a GPU, and Cyveyl scenes, use every processor core.
- `python.wrangle` refuses a script that leaves a wrong number of heights.

### Fixed

- Adjacent terrain tiles sample a shared grid. The solver expands the margin around each tile to reduce seams after erosion.
- Cloth tears now remove triangles, soft bodies preserve their shape during rotation and crowd repulsion is independent of agent order.
- Unknown node parameters, ports, zones, modes and building rules give an error instead of being ignored.
- Exports deleted from disk are written again, files are replaced only once complete, and paths with accents work.
- Damaged GLB, USDA, OBJ, EXR and FBX files give an error instead of crashing.
- Hand-drawn roads bridge water and join the network. Vegetation stays off roads, buildings and water.
- Ruins keep the wall, roof and floor colors of the intact building.
- Seedxel no longer crashes on exit when it is used from a global object on Linux.
- Roads drawn with `override.spline_edit` are continuous in the mask at any map size.
- `world.tiled_cook` writes its manifest in the requested folder when the path has accents, and reports a folder that it cannot create.
- Nodes that read a fallback result run again with it, instead of keeping the previous result.
- Digital assets run again when a file that they read changes, write deleted exports again, and give an error when they contain themselves.
- Damaged `.sxa` files give an error instead of crashing, and a shader left incomplete in the cache is compiled again.
- The Cyveyl renderer recovers after a graphics driver reset.
- Extreme sizes, offsets and wind no longer produce infinite coordinates.
- Shaders compile with the Slang version that the build downloads.
- Windows builds with a non-English compiler track header changes again.

## [0.1.0] - 2026-12-14
<!-- cyinstaller: severity=optional -->

### Added

- Build terrain, roads, cities and vegetation with the procedural graph editor.
- Render scenes, generate PBR textures and export to Unreal Engine with Live Link.
- Use the same graph operations through MCP and the Python SDK.
- Install Seedxel with CyInstaller or extract a portable copy. Open the bilingual manual from Studio.
