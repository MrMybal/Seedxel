---
id: studio
title: Work in Studio
description: Edit a graph, select its output and move the camera.
section: User guide
order: 1
revision: 4
---

## Open a graph {#graph}

Start `seedxel-studio`. Choose **File → Open Graph (.sxg)…** and select [valley.sxg](doc:overview#save). To explore a larger scene, save your work first and choose **Graph → Load Unified World Showcase**. Loading a demo replaces the current graph.

```steps
{"items":[{"title":"Find the terrain","body":"In **Procedural Graph**, click **Auto Layout** if the nodes overlap. Select **AlpineTerrain** in the valley example.","result":"The **Inspector** shows the terrain parameters."},{"title":"Try a second seed","body":"Change the seed from 1337 to 1338. Click **Recook** to evaluate the graph.","result":"The terrain features move. Keep the same seed when comparing other settings."},{"title":"Inspect one stage","body":"Select a node and choose **Set As Output** in the Inspector. Repeat with the last node to include the downstream steps again.","result":"The preview now comes from the chosen output."}]}
```

**Ctrl+Z** and **Ctrl+Y** move through graph history. Use **File → Save Graph (.sxg)…** with a new name to keep both variants. **F1** opens this page. The **Help** menu also offers French.

Studio asks before closing a graph with unsaved changes. You can also open a graph by passing its path: `seedxel-studio valley.sxg`.

## Inspect the scene {#camera}

Enable **3D Perspective** in **Viewport Preview**. Drag with the right mouse button to orbit, with the middle button to move, and scroll to zoom. Use **Reset Cam** to frame the output again. Compare **3D Lit**, **3D Normals** and **3D Depth** to distinguish lighting from surface orientation and distance. Turn off **3D Perspective** to [inspect terrain layers](doc:terrain#layers).

Raise **Section (m)** to hide everything above that height and look into the rooms. It counts from the ground floor of the building nearest to the middle of the view. Set it back to `off` to close the buildings. **Wind** bends trees and plants, and **Animate** keeps them moving. These two need the native renderer or Cyveyl in raster mode.

## Paint zones and draw roads {#paint}

Open **Paint** and enable **3D Perspective**. Choose a district, **Forest**, **Water**, **Raise** or **Lower**, set the radius and drag with the left mouse button on the terrain. Seedxel adds the edit node to your graph. **Draw Road** places one point per click. **Remove last** takes back the latest stroke or point, and **Orbit** puts the tool away.

## Replay a destruction {#timeline}

Set a [destruction node](doc:destruction) as output and open **Destruction Timeline**. Press **Play**, step frame by frame or drag the slider. The viewport shows the pieces at that moment. This does not change the exported animation.

## Use the console {#console}

Type `help` in **AI Copilot & MCP Console** and press Enter. This panel recognizes a limited set of commands and operator names. `unified` loads a scene, `winter` adds a seasonal node and `ops` lists available operators. Save before switching scenes.

The **Wrangle Code Editor** can add Slang or Python nodes. **Apply & Cook** runs the edited code. Review graphs and scripts before opening them, since Python runs with your local permissions.

## Install and update Seedxel {#updates}

Run the offline setup for your platform, install the Debian package, or extract the entire portable ZIP into a writable directory. Launch `bin/seedxel-studio`. Keep `_cyinstall` beside `bin`. Move the whole directory when moving a portable copy. Its settings live in `UserData/config`, and the default working folder is `Projects`.

Save your graph before updating. Choose **Help → Check for updates…** or run the bundled `CyInstallerUpdate` in a portable copy. Automatic checks are off by default. You can enable them in **Help** for a daily check. Online updates require publicly readable GitHub releases. If access is private, use a newer offline installer or extract the new portable ZIP separately and copy your `Projects` and `UserData` folders with Studio closed.

**Moving from 0.1.0 to 0.2.0** — If you installed the Debian package, use your package manager to install the new `.deb`. For an offline setup, close Studio and run the installer for your platform. In all cases, keep your exports and [check older graphs](doc:troubleshooting#upgrade) before cooking them again.

Studio confirms a successful startup after displaying its first frame. If an update fails to start, follow the recovery prompt on the next launch. When closing with unsaved edits, a managed copy writes a `Recovery-*.sxg` file in its projects folder. Look for an adjacent `.draft.txt` file if you were editing wrangle code.
