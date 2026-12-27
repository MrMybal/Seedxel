---
id: terrain
title: Sculpter et lire le terrain
description: Comparez altitude et pente avant de modifier un versant.
section: Guide d’utilisation
parent: studio
order: 2
sourceRevision: 3
---

## Lire les couches {#layers}

Ouvrez le graphe de la vallée et désactivez **3D Perspective**. Dans **Layer View**, passez de **Height** à **Slope**. Déplacez le séparateur ci-dessous pour comparer les mêmes pixels. Sur la carte d’altitude, les tons clairs signalent les hauteurs. Sur la carte de pente, le vert indique les zones planes et l’ambre les pentes plus fortes. Un plateau clair peut donc être plat.

```image
{"id":"relief","src":"assets/height.png","compare":"assets/slope.png","labels":["Altitude","Pente"],"alt":"Comparaison de l’altitude en niveaux de gris et des pentes en vert et ambre dans la même vallée","controls":"minimal"}
```

Utilisez **Flow** pour suivre les écoulements et **Curvature** pour distinguer les crêtes des creux. Choisissez une sortie après `terrain.masks_gpu` pour conserver les masques calculés.

## Relever une crête {#brush}

1. Dans l’aperçu 2D, activez **Artist Sculpt Brush**. Réglez **Radius** sur 0,05 et **Height +m** sur 10.
2. Cliquez une fois sur le versant. Studio crée ou complète un nœud `override.paint_mask` en sortie.
3. Examinez **Height** ou revenez en **3D Perspective**. Une hauteur négative creuse le terrain. Annulez avec **Ctrl+Z**.

Une retouche en sortie conserve les calculs des étapes précédentes. Pour que les cours d’eau suivent la nouvelle crête, placez la retouche avant l’étape d’hydrologie et relancez le calcul.

## Simuler une crue {#flood}

Reliez `sim.neural_fluid` à un champ de hauteur. Réglez **Fluid Scenario** sur `dam_break` pour simuler une rupture de barrage. Calculez la scène deux fois en ne changeant que **Domain Boundary**.

- Avec `closed`, les bords retiennent l’eau. Comparez les volumes initial et final dans `fluid_initial_volume_m3` et `fluid_total_volume_m3`.
- Avec `open`, l’eau peut quitter la carte. La métadonnée `fluid_boundary_outflow_m3` indique le volume écoulé hors de la carte, en mètres cubes.

## Exporter deux tuiles voisines {#tiles}

Enregistrez le texte suivant dans `tiles.json` dans un dossier accessible en écriture.

```json
{"tiles_x":2,"tiles_y":1,"tile_resolution":128,"output_dir":"tiles"}
```

Dans ce même dossier, lancez `seedxel-cli invoke world.tiled_cook tiles.json`. La commande utilise le terrain de démonstration et écrit deux fichiers EXR et le manifeste `tiles/world_tiles.json`. Vérifiez `max_border_seam_error`. La valeur zéro indique que les altitudes coïncident sur le bord commun. Le calcul peut élargir la marge des tuiles pour l’érosion. `effective_halo_cells` donne sa largeur réelle en cellules.

Pour votre propre terrain, appelez `world.tiled_cook` dans la [session qui contient le graphe](doc:automation#session). Il faut une source `terrain.generate_gpu`. Pour chaque nœud `terrain.remap`, fixez la même plage sur toutes les tuiles avec `input_max` supérieur à `input_min`.

Pour essayer un chemin accentué, remplacez `tiles` par `relief/été` dans `output_dir`. Recherchez ensuite `relief/été/world_tiles.json`. En cas d’échec, vérifiez que vous pouvez créer un dossier à cet emplacement.

## Observer l’eau en hiver {#winter}

Enregistrez le graphe puis chargez **Graph → Load Hydrology + Winter Biome Demo**. Activez **3D Perspective**. Dans la console, lancez `hiver` pour ajouter une couche hivernale. Observez le contraste de l’eau bleue sur la neige puis comparez avec `automne`.

```image
{"id":"snow","src":"assets/winter.png","alt":"Cours d’eau et lacs bleus sur un relief montagneux enneigé","controls":"minimal"}
```
