# Seedxel 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [Build instructions](README.md#installation)

This source version includes the desktop editor, the command-line application and optional Python bindings. The separate SeedxelUE 0.1.0 plugin is marked **Beta** in its Unreal descriptor.

## What you can do

- Edit and save node graphs, compare terrain masks and inspect 3D views with lighting, normals or depth.
- Simulate erosion and drainage, place roads, assemble city blocks and generate vegetation. Five digital assets in [assets/presets](assets/presets) illustrate reusable subgraphs.
- Export floating-point EXR maps, GLB geometry or an Unreal world folder. Use a persistent MCP session or Python to run a graph repeatedly.
- Read the [offline manual](Documentation/Documentation.html#/en/overview) in English or French. Press F1 in Studio to open the graph guide.

## Limits

- Offscreen 3D rendering still requires Vulkan. Keep the shader directory accessible after moving a build.
- The Studio console recognizes a defined vocabulary. Type `help` for the supported commands.
- The CLI’s `export-ue5` command starts with the city demo. For other scenes, use the export node in your graph. The Unreal importer handles foliage instances, simplified colliders and smart object points. Complete landscape and building assembly is project-specific.

[Report a problem](https://github.com/MrMybal/Seedxel/issues) with the platform, steps and expected result.
