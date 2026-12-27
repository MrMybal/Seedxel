<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Offline manual</a><br>
      <a href="https://github.com/MrMybal/Seedxel">GitHub repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Procedural world creation</strong><br>
      <sub>Studio · CLI · Python · MCP</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Application license</sub><br><a href="LICENSE"><strong>GPL-3.0-or-later</strong></a></p>
      <p><sub>Release</sub><br><a href="VERSION.md"><strong>0.2.0</strong></a><br><a href="https://github.com/MrMybal/Seedxel/releases/tag/v0.2.0">Download</a></p>
      <sub>Windows · Linux</sub>
    </td>
  </tr>
</table>

<h1 align="center">Seedxel</h1>

Seedxel is a C++20 editor and command-line engine for artists and developers building procedural environments. Start with a heightfield, trace roads over the slopes, then populate the district with buildings and trees. Save the graph to revisit a decision or render another view from a script.

> **Seedxel 0.2.0** · Explore interiors, grow a forest and replay a building collapse. CPU terrain generation and previews now use multiple cores. See the [version notes and limitations](VERSION.md) and [changelog](CHANGELOG.md).

[![Seedxel render of a district with terraced streets, trees and a lake](Documentation/DocData/assets/unified.png)](Documentation/DocData/assets/unified.png)

*Unified World Showcase from the 0.1.0 release. The same seed can produce a different landscape in 0.2.0.*

## From terrain to district

In Studio, choose **Graph → Load Unified World Showcase**. Switch between perspective and layer views to find where a road crosses a slope. Select an earlier node as the output to inspect the land before the roads were added. Save the graph as a `.sxg` file to keep editing it.

Enable **3D Perspective** and raise **Section (m)** to look inside the buildings. Try [growing a forest](Documentation/Documentation.html#/en/city/forest) along the roads or [setting off a blast](Documentation/Documentation.html#/en/destruction/blast). Use the [Destruction Timeline](Documentation/Documentation.html#/en/studio/timeline) to step through the collapse.

The same terrain tools can produce a winter landscape. The hydrology demo routes water through the valleys and adds seasonal snow.

[![Channels and lakes in the winter terrain demo](Documentation/DocData/assets/winter.png)](Documentation/DocData/assets/winter.png)

- **Terrain and volumes** — Simulate erosion in soil and bedrock, expose rock strata and talus, and generate waterfalls. Paint masks in the viewport, stream terrain tiles or sculpt caves with signed distance fields.
- **Cities and landscapes** — Draw roads or generate networks with roundabouts, viaducts, tunnels, railways and quays. Apply CGA rules to city blocks and modular façades with door and window openings. Furnish the interiors, and place farms, pylons and forests that age over the years.
- **Rendering and simulation** — Inspect a scene with native Vulkan or optional Cyveyl, adjust the light and rain, and simulate traffic, crowds, fluids or cloth. Destroy buildings with blasts, earthquakes, fires or floods. Export animated USD and vertex animation textures.
- **Interchange** — Read FBX and Blender files, exchange GLB, OBJ and USDA meshes, and export EXR maps or a GLB scene with PBR textures. Send scene updates to the Unreal Engine 5.5+ plugin over Live Link on `127.0.0.1:47821`.
- **Automation** — Launch `seedxel-cli mcp` over stdio or call `session.invoke("graph.list_operators")` in the Python SDK. The [agent guide](Documentation/Documentation.html#/en/automation) covers editing, rendering and Live Link. The [Python guide](Documentation/Documentation.html#/en/python) covers the optional model workers.

---

## Installation

| x64 platform | Offline installer | Portable edition |
| --- | --- | --- |
| Windows | [Setup.exe](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-win-x64-setup.exe) | [ZIP](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-win-x64-portable.zip) |
| Linux | [Setup.run](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-linux-x64-setup.run) · [Debian](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-linux-x64.deb) | [ZIP](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-linux-x64-portable.zip) |

Use a Vulkan 1.3 driver, including for offscreen rendering. Studio needs a desktop session. The [manual](Documentation/Documentation.html#/en/overview) is ready to read without compiling anything. Open `Documentation/Documentation.html` from disk and keep `DocData` alongside it. GitHub displays the HTML source.

With a CyInstaller package, run the offline setup (`-setup.exe` on Windows or `-setup.run` on Linux), install the Debian package, or extract the entire `-portable.zip` into a writable folder. Start `bin/seedxel-studio` and keep `_cyinstall` beside `bin`. Portable copies keep settings in `UserData` and projects in `Projects`. See [updates and recovery](Documentation/Documentation.html#/en/studio/updates) and [building packages](.cyinstaller/README.md).

**Upgrading from 0.1.0?** Back up your graphs and exports, then choose **Help → Check for updates…** in Studio. In a portable copy you can also run `CyInstallerUpdate`. [Cook a copy of the graph](Documentation/Documentation.html#/en/troubleshooting/upgrade) before replacing the originals. Terrain, rivers and vegetation can change for the same seed.

On Linux, make the `.run` file executable before launching it. If you installed the Debian package, upgrade with the new `.deb`. The bundled Python extension requires CPython 3.12 x64.

## Source and build

Use Git, CMake 3.25+ for the version 6 presets, Ninja and a C++20 compiler. Install Python 3.10+ with development files to build the optional extension. The first configuration downloads missing dependencies and the Slang compiler. You can point `SEEDXEL_SLANG_DIR` at a local installation containing `bin/slangc`.

```sh
git clone https://github.com/MrMybal/Seedxel.git
cd Seedxel
```

### Windows x64

Run in a Visual Studio 2022 x64 developer prompt.

```bat
cmake --preset windows-release
cmake --build --preset windows-release
ctest --preset windows-release --output-on-failure
build\windows-release\bin\seedxel-cli.exe gpu-info
build\windows-release\bin\seedxel-studio.exe
```

### Linux x64

Install the SDL window system and Vulkan development packages for your distribution. The [Ubuntu package list](.github/ci.yml.example) is a starting point.

```sh
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release --output-on-failure
./build/linux-release/bin/seedxel-cli gpu-info
./build/linux-release/bin/seedxel-studio
```

<details>
<summary>Headless builds and optional libraries</summary>

Use `headless-release` in all three preset commands to omit Studio. Add `-DSEEDXEL_BUILD_PYTHON=OFF` during configuration to skip the extension. The build looks for CyMCPSDK and CyUI in sibling checkouts before fetching the pinned sources. Use `FETCHCONTENT_SOURCE_DIR_<NAME>` to provide local sources.

The [dependency configuration](cmake/SeedxelDeps.cmake) detects optional engine libraries under `SEEDXEL_CYNGINE_ROOT`. The [standalone build example](.github/ci.yml.example) lists the switches to disable them. Run the full test suite locally with a Vulkan-capable device.

</details>

### Render without Studio

Add the selected build’s `bin` directory to PATH or use the full executable path.

```sh
seedxel-cli render-3d unified --out town.png --width 1024 --height 768 --export-glb town.glb
seedxel-cli demo --graph valley.sxg --out terrain.png --exr height.exr --glb ground.glb
seedxel-cli cook valley.sxg --preview slope.png --viz 2
```

The first command exports the [whole scene](Documentation/Documentation.html#/en/exports/scene). The second saves the editable terrain and its mesh. When reopening an older graph, [check the generation and import settings](Documentation/Documentation.html#/en/troubleshooting/upgrade) before replacing any exports.

Only open trusted graphs. A `python.wrangle` node can execute local Python code.

---

## License

Seedxel is licensed under the [GNU General Public License, version 3 or later](LICENSE) (`GPL-3.0-or-later`). The standalone [SeedxelUE plugin](integrations/unreal_plugin/SeedxelUE/README.md) retains its [MIT license](integrations/unreal_plugin/LICENSE) and calls the CLI as a separate process.

### Components

This index complements the full notices distributed with the components.

| Library · source | License · terms | Use |
| --- | --- | --- |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Vulkan API declarations, terms vary by file |
| [volk](https://github.com/zeux/volk) · [VMA](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) · [MIT](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/blob/v3.2.1/LICENSE.txt) | Vulkan loading and GPU memory |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) | Shader compilation at build time and for runtime code |
| [stb](https://github.com/nothings/stb) · [ufbx](https://github.com/ufbx/ufbx) | [MIT or public domain](https://github.com/nothings/stb/blob/master/LICENSE) · [MIT or Unlicense](https://github.com/ufbx/ufbx/blob/v0.18.0/LICENSE) | PNG output and FBX import |
| [TinyEXR](https://github.com/syoyo/tinyexr) · [miniz](https://github.com/syoyo/tinyexr/tree/v1.0.9/deps/miniz) | [BSD-3-Clause, OpenEXR](https://github.com/syoyo/tinyexr/blob/v1.0.9/tinyexr.h) · [MIT](https://github.com/syoyo/tinyexr/blob/v1.0.9/deps/miniz/miniz.c) | EXR exchange and compression |
| [CyMCPSDK](https://github.com/MrMybal/CyMCPSDK) · [nlohmann/json](https://github.com/nlohmann/json) | [MIT](https://github.com/MrMybal/CyMCPSDK/blob/HEAD/LICENSE) · [MIT](https://github.com/nlohmann/json/blob/HEAD/LICENSE.MIT) | MCP, graph serialization and JSON tools |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) · [PicoSHA2](https://github.com/okdshin/PicoSHA2) · [libcurl](https://curl.se/libcurl/) | [MIT](https://github.com/yhirose/cpp-httplib/blob/HEAD/LICENSE) · [MIT](https://github.com/okdshin/PicoSHA2/blob/HEAD/LICENSE) · [curl](https://curl.se/docs/copyright.html) | SDK dependencies, HTTP modules optional |
| [SDL3](https://github.com/libsdl-org/SDL) · [Dear ImGui](https://github.com/ocornut/imgui) · [CyUI](https://github.com/MrMybal/CyUI) | [zlib](https://github.com/libsdl-org/SDL/blob/release-3.2.10/LICENSE.txt) · [MIT](https://github.com/ocornut/imgui/blob/HEAD/LICENSE.txt) · [MIT](https://github.com/MrMybal/CyUI/blob/HEAD/LICENSE) | Studio windows, input and widgets |
| [Python](https://www.python.org/) · [nanobind](https://github.com/wjakob/nanobind) · [robin-map](https://github.com/Tessil/robin-map) | [PSF](https://docs.python.org/3/license.html) · [BSD-3-Clause](https://github.com/wjakob/nanobind/blob/v2.5.0/LICENSE) · [MIT](https://github.com/Tessil/robin-map/blob/HEAD/LICENSE) | Optional extension and scripts |
| [CySokl](https://github.com/MrMybal/CySokl) · [CySkalyr](https://github.com/MrMybal/CySkalyr) · [Cyphys](https://github.com/MrMybal/Cyphys) · [Cyprism](https://github.com/MrMybal/Cyprism) · [CyVekyr](https://github.com/MrMybal/CyVekyr) · [CyKine](https://github.com/MrMybal/CyKine) | [MIT](https://opensource.org/license/mit) | Optional math, physics, mesh, navigation and rig adapters |
| [CyNNL](https://github.com/MrMybal/CyNNL) · [CyNSD](https://github.com/MrMybal/CyNSD) · [CyNCH](https://github.com/MrMybal/CyNCH) · [CyNFS](https://github.com/MrMybal/CyNFS) · [CyNSB](https://github.com/MrMybal/CyNSB) | [MIT](https://opensource.org/license/mit) | Optional learning and simulation libraries |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/CyDoc.LICENSE.txt) | Offline reader and manual generator |
| [Marked](https://github.com/markedjs/marked) · [Prism](https://github.com/PrismJS/prism) · [esbuild](https://github.com/evanw/esbuild) | [MIT + Markdown BSD-3-Clause](https://github.com/markedjs/marked/blob/v17.0.6/LICENSE.md) · [MIT](https://github.com/PrismJS/prism/blob/HEAD/LICENSE) · [MIT](https://github.com/evanw/esbuild/blob/HEAD/LICENSE.md) | Documentation build only |

## References

- [Studio guide](Documentation/Documentation.html#/en/studio/graph) · [CLI](Documentation/Documentation.html#/en/cli/cook) · [Python](Documentation/Documentation.html#/en/python/preview)
- [Preset library](assets/presets) · [Version notes](VERSION.md) · [Report an issue](https://github.com/MrMybal/Seedxel/issues)
