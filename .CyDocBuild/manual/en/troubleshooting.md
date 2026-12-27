---
id: troubleshooting
title: Troubleshooting
description: Identify GPU, shader, graph and export problems.
section: User guide
order: 7
revision: 3
---

## The preview is blank {#gpu}

Run `seedxel-cli gpu-info`. If `available` is false, read `init_error` and check the Vulkan driver. A headless render still needs a Vulkan device. If the device is available, try `seedxel-cli demo --out test.png` in a writable directory to isolate the problem.

## A shader is missing {#shaders}

Set `SEEDXEL_SHADER_DIR` to the directory containing the compiled `.spv` files, including `terrain_height.comp.spv`. For runtime Slang code, set `SEEDXEL_SLANGC` to the compiler executable. Restart the application so it receives the new environment.

## A graph fails or the export looks wrong {#output}

- **Unknown operator** — Check `ops` in the Studio console. Confirm that the graph’s operator types are available in this build. A preset wrapper and a graph have [different layouts](doc:cli#cook).
- **Missing heightfield** — Select a node that still provides a height layer, choose **Set As Output** and recook before exporting EXR.
- **Unexpected PNG** — The Studio preview export writes a layer image. Save the graph, then run [render-3d](doc:cli#camera) for a perspective view.

## Check an .sxa subgraph {#assets}

If you change a file read by a subgraph or delete one of its exports, cook again. Seedxel reevaluates the subgraph and recreates the missing export. Check the destination directory before recooking.

- **Invalid .sxa digital asset** — Restore a known good copy. A [standalone graph](doc:cli#cook) and a preset have different layouts.
- **contains itself** — Look for a circular reference, including in nested subgraphs. Remove the reference back to the parent preset.
- **Parameter without a target** — Check the internal node ID and the name of the parameter exposed by the preset.

## Reopen an older graph {#upgrade}

Keep the original exports and cook a copy of the graph in a separate directory. Changes to erosion, river routing and object placement can give different results for the same seed.

- **Unknown parameter or port** — Call `graph.list_operators` in an [MCP session](doc:automation#discover). Check the names under `params` and the port counts in `inputs` and `outputs`. Port numbering starts at zero.
- **Denser vegetation** — On maps larger than 1,024 × 1,024 m, `foliage.ecosystem` increases the number of candidate points in proportion to the area. Turn off **Scale With Area** to keep the configured count.
- **glTF import refused** — Export the model again as binary glTF (`.glb`). Renaming a text `.gltf` file will not convert it.
- **Script refused** — For training or generation nodes, check the [script directories and Python path](doc:python#workers).

## Help opens without navigation {#help}

Restore the complete `Documentation` directory next to `bin`, including `DocData`. Open `Documentation.html` directly. Use **Ctrl+K** to find a page and the language selector to switch between English and French.
