---
id: studio
title: Work in Studio
description: Edit a graph, select its output and move the camera.
section: User guide
order: 1
revision: 1
---

## Open a graph {#graph}

Start `seedxel-studio`. Choose **File → Open Graph (.sxg)…** and select [valley.sxg](doc:overview#save). To explore a larger scene, save your work first and choose **Graph → Load Unified World Showcase**. Loading a demo replaces the current graph.

```steps
{"items":[{"title":"Find the terrain","body":"In **Procedural Graph**, click **Auto Layout** if the nodes overlap. Select **AlpineTerrain** in the valley example.","result":"The **Inspector** shows the terrain parameters."},{"title":"Try a second seed","body":"Change the seed from 1337 to 1338. Click **Recook** to evaluate the graph.","result":"The terrain features move. Keep the same seed when comparing other settings."},{"title":"Inspect one stage","body":"Select a node and choose **Set As Output** in the Inspector. Repeat with the last node to include the downstream steps again.","result":"The preview now comes from the chosen output."}]}
```

**Ctrl+Z** and **Ctrl+Y** move through graph history. Use **File → Save Graph (.sxg)…** with a new name to keep both variants. **F1** opens this page. The **Help** menu also offers French.

## Inspect the scene {#camera}

Enable **3D Perspective** in **Viewport Preview**. Drag with the right mouse button to orbit and scroll to zoom. Use **Reset Cam** to frame the output again. Compare **3D Lit**, **3D Normals** and **3D Depth** to distinguish lighting from surface orientation and distance. Turn off **3D Perspective** to [inspect terrain layers](doc:terrain#layers).

## Use the console {#console}

Type `help` in **AI Copilot & MCP Console** and press Enter. This panel recognizes a limited set of commands and operator names. `unified` loads a scene, `winter` adds a seasonal node and `ops` lists available operators. Save before switching scenes.

The **Wrangle Code Editor** can add Slang or Python nodes. **Apply & Cook** runs the edited code. Review graphs and scripts before opening them, since Python runs with your local permissions.
