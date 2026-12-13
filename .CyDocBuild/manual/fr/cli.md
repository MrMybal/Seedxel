---
id: cli
title: Calcul en ligne de commande
description: Recalculez un graphe enregistré et choisissez un aperçu ou un rendu en perspective.
section: Guide d’utilisation
order: 3
sourceRevision: 1
---

## Réutiliser un graphe {#cook}

Exécutez ces commandes dans le même dossier. La première enregistre un graphe. La seconde le relit et produit une carte de pente en conservant le fichier initial.

```sh
seedxel-cli demo --graph valley.sxg --out terrain.png
seedxel-cli cook valley.sxg --preview slope.png --viz 2
```

| `--viz` | Aperçu | Éléments à observer |
| --- | --- | --- |
| 0 | Ombrage | Forme générale |
| 1 | Altitude | Points bas et hauteurs |
| 2 | Pente | Zones planes et falaises |
| 3 | Écoulement | Trajets de l’eau |
| 4 | Courbure | Crêtes et creux |

Employez `--out` avec `demo` et `--preview` avec `cook`. Un préréglage `.sxa` contient un graphe et des paramètres exposés. La CLI attend un graphe `.sxg` autonome. En C++, chargez et enregistrez les préréglages avec `sx::graph::load_digital_asset` et `sx::graph::register_digital_asset` déclarées dans `sx/graph/digital_asset.hpp`.

## Choisir une caméra {#camera}

```sh
seedxel-cli render-3d valley.sxg --out normals.png --mode 1
seedxel-cli render-3d sdf --out arch.png --width 1280 --height 720 --yaw 0.8 --pitch 0.4
```

`--mode` sélectionne les surfaces éclairées (0), les normales (1) ou la profondeur (2). Les angles sont en radians. Conservez les mêmes angles et dimensions pour comparer deux graphes. Les scènes intégrées sont `world`, `city`, `unified`, `sdf` et `ruins`.

Utilisez les [exports de géométrie](doc:exports#formats) pour travailler dans une autre application.
