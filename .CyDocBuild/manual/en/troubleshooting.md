---
id: troubleshooting
title: Troubleshooting
description: Identify GPU, shader, graph and export problems.
section: User guide
order: 7
revision: 1
---

## The preview is blank {#gpu}

Run `seedxel-cli gpu-info`. If `available` is false, read `init_error` and check the Vulkan driver. A headless render still needs a Vulkan device. If the device is available, try `seedxel-cli demo --out test.png` in a writable directory to isolate the problem.

## A shader is missing {#shaders}

Set `SEEDXEL_SHADER_DIR` to the directory containing the compiled `.spv` files, including `terrain_height.comp.spv`. For runtime Slang code, set `SEEDXEL_SLANGC` to the compiler executable. Restart the application so it receives the new environment.

## A graph fails or the export looks wrong {#output}

- **Unknown operator** — Check `ops` in the Studio console. Confirm that the graph’s operator types are available in this build. A preset wrapper and a graph have [different layouts](doc:cli#cook).
- **Missing heightfield** — Select a node that still provides a height layer, choose **Set As Output** and recook before exporting EXR.
- **Unexpected PNG** — The Studio preview export writes a layer image. Save the graph, then run [render-3d](doc:cli#camera) for a perspective view.

## Help opens without navigation {#help}

Restore the complete `Documentation` directory next to `bin`, including `DocData`. Open `Documentation.html` directly. Use **Ctrl+K** to find a page and the language selector to switch between English and French.
