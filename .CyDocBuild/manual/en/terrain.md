---
id: terrain
title: Sculpt and inspect terrain
description: Compare elevation and slope before editing a hillside.
section: User guide
parent: studio
order: 2
revision: 1
---

## Read the layers {#layers}

Open the valley graph and disable **3D Perspective**. Switch **Layer View** from **Height** to **Slope**. Drag the divider below to compare the same pixels. Bright terrain is high in the height view. In the slope view, green means flatter ground and amber marks steeper ground. A bright plateau can still be flat.

```image
{"id":"relief","src":"assets/height.png","compare":"assets/slope.png","labels":["Elevation","Slope"],"alt":"Elevation in grayscale compared with the green and amber slope map of the same valley","controls":"minimal"}
```

Use **Flow** to trace drainage and **Curvature** to separate ridges from hollows. Choose an output after `terrain.masks_gpu` to retain the computed masks.

## Raise a ridge {#brush}

1. In the 2D preview, enable **Artist Sculpt Brush**. Set **Radius** to 0.05 and **Height +m** to 10.
2. Click once on the hillside. Studio creates or extends an `override.paint_mask` node at the output.
3. Inspect **Height** or return to **3D Perspective**. A negative height lowers the ground. Undo with **Ctrl+Z**.

An edit at the output leaves earlier calculations unchanged. If you need rivers to follow your new ridge, place the edit before the hydrology step and cook again.

## Inspect winter water {#winter}

Save your graph and load **Graph → Load Hydrology + Winter Biome Demo**. Enable **3D Perspective**. In the console, run `winter` to add a winter layer. Inspect the blue water against the snow and compare with `autumn`.

```image
{"id":"snow","src":"assets/winter.png","alt":"Blue channels and lakes on a snow-covered mountain surface","controls":"minimal"}
```
