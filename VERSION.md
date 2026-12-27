# Seedxel 0.2.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [Installation](README.md#installation)

[Download for Windows or Linux x64](https://github.com/MrMybal/Seedxel/releases/tag/v0.2.0) · [Full changelog](CHANGELOG.md)

## What’s new

- Inspect buildings in section, lay out intersections and watch a [forest](Documentation/Documentation.html#/en/city/forest) grow. The preview distinguishes tree species and shows shrubs, rocks and dead wood.
- [Schedule a blast](Documentation/Documentation.html#/en/destruction/blast) and replay the collapse one frame at a time. MCP and Python can also page through buildings and destruction frames.
- CPU terrain generation, previews and Cyveyl scene preparation use multiple cores. Cyveyl can resume rendering after a driver reset.
- Reusable `.sxa` subgraphs run again when an input file changes or an export is deleted. Tile output paths can contain accents.

## Upgrade from 0.1.0

Back up your graphs and exports. In Studio, choose **Help → Check for updates…**. See [updates and recovery](Documentation/Documentation.html#/en/studio/updates) for portable copies and offline installation.

[Cook a copy](Documentation/Documentation.html#/en/troubleshooting/upgrade) in a new directory. Erosion, streams and object placement can change for the same seed. For [tiled terrain](Documentation/Documentation.html#/en/terrain/tiles), set a fixed input range on each `terrain.remap` node. To import a glTF model, export it as a binary `.glb` file.

The bundled SDK targets CPython 3.12 x64. The [SeedxelUE plugin](https://github.com/MrMybal/Seedxel/tree/v0.2.0/integrations/unreal_plugin) remains a separate beta. Move assets you want to keep out of `/Game/SeedxelLive/<actor>` before the next Live Link sync.

## Limits

- Offscreen 3D rendering still requires Vulkan. Keep the shader directory accessible after moving a build.
- The Studio console recognizes a defined vocabulary. Type `help` for the supported commands.
- The CLI’s `export-ue5` command starts with the city demo. For other scenes, use the export node in your graph. The Unreal importer handles foliage instances, simplified colliders and smart object points. Complete landscape and building assembly is project-specific.

[Report a problem](https://github.com/MrMybal/Seedxel/issues) with the platform, steps and expected result.
