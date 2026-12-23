---
id: automation
title: Automate a session
description: Discover operator parameters and keep a graph alive with MCP.
section: User guide
order: 5
revision: 4
---

## Discover operations {#discover}

Run `seedxel-cli describe` to list operations and their argument schemas. To inspect the node types, create a UTF-8 file named `args.json` containing only `{}`. Then run

```sh
seedxel-cli invoke graph.list_operators args.json
```

Find `terrain.generate_gpu` and inspect the names and defaults under `params`. The **operation** `graph.add_node` edits a graph. The **operator** `terrain.generate_gpu` identifies a node in that graph.

## Keep changes across calls {#session}

Each `invoke` process starts with its own demo graph. To keep edits, configure a trusted local MCP client to launch the absolute path to `seedxel-cli` with the single argument `mcp` and the **stdio** transport. Leave standard output for protocol messages.

1. Call `graph.get` with `{}`. Locate the ID of the terrain generator.
2. Call `graph.set_param` to change the seed. For node 1 use `{"node_id":1,"param":"seed","value":1338}`. Substitute the ID you found.
3. Call `graph.cook` with `{}` to evaluate the output. Check `ok`, then call `graph.get` again to retrieve the changed graph before closing the session.

Use a dedicated working directory. The session can write exports and run graph code. Only load trusted graphs and limit the client’s access to the files it needs.

For control within a script, see [Python sessions](doc:python#preview).

## Edit a world with an agent {#world}

Save the object returned by `graph.get` before replacing a graph. To restore it, pass that object as the `graph` argument of `graph.load_json`. The following calls share a single session. Replace the sample node IDs with the IDs returned by the tools.

1. Call `graph.reset` with `{"scene":"unified"}` and keep its `output_node`. This scene includes rock strata, waterfalls, roads, railways, districts, building rules and farmland.
2. Call `graph.add_node` with `{"type":"edit.paint_zone_mask","params":{"strokes_json":[{"x":420,"z":460,"radius":45,"zone":"Park","strength":1}]}}`. The added node becomes the output.
3. Link the previous output to the new ID using `graph.connect` with `{"from_node":18,"to_node":19}`. Run `graph.cook` and check `metadata.paint_strokes_applied`. To add a road, repeat with `edit.draw_road_spline` and a `points_json` array of objects containing `x` and `z`.
4. Call `graph.render_3d_view` with `{"path":"night.png","time_of_day":2,"rain_wetness":0.5}`. Inspect `backend`, `cyveyl_mode` and `used_camera`. Use `gpu.info` to check availability. Manual camera targets and distance require `auto_frame` set to `false`.
5. Use `graph.set_output` with `{"node_id":18}` to return to the original branch. Pass `target_node` to cook or render another branch once.

To disconnect the node added in step 2, call `graph.disconnect` with `{"to_node":19,"to_port":0}`. To remove the node and its links, call `graph.remove_node` with `{"node_id":19}`. Check the resulting output in `output_node`.

To see inside rooms, add `"section_height_m":2` to the render arguments in step 4. Set it back to zero to restore the roofs. With the native renderer, set `wind_strength` between 0 and 2 and vary `wind_time_s` between renders to animate vegetation.

Use `graph.list_operators` for current parameters, including `city.assemble_modular_kit`, `foliage.generate_tree_mesh`, `mat.generate_pbr_textures`, `sim.fluid_3d_eulerian`, `sim.crowd_and_traffic` and `physics.material_fracture`. Connect `physics.export_destruction_anim` to a simulated destruction scene for USD and vertex animation textures. File paths appear in the cook metadata.

To examine a large city without reading all of it, call `city.summary`, then `city.list_buildings` page by page and `city.get_building` for one of them. After a destruction, use `destruction.summary`, `destruction.list_pieces` and `destruction.get_frames` in the same way. Take back an edit with `graph.undo` and restore it with `graph.redo`.

## Publish a scene locally {#live}

Call `io.export_scene_glb` with `{"path":"town.glb"}` for a complete scene. Pass the same path to `io.inspect_scene_glb` to check the named material slots and embedded image count before import. To notify Unreal, start `live_link.control` with `{"action":"start"}`, connect the plugin to `127.0.0.1:47821` and poll with `{"action":"poll"}`. Add `"publish":true` to the export arguments. Check `delivered` and `revision`. The agent session processes incoming requests when polling or publishing. Use `{"action":"stop"}` to close the listener.

Before publishing again, [move any Unreal assets you want to keep](doc:exports#live).
