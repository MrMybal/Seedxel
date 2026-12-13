---
id: terrain
title: Sculpter et lire le terrain
description: Comparez altitude et pente avant de modifier un versant.
section: Guide d’utilisation
parent: studio
order: 2
sourceRevision: 1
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

## Observer l’eau en hiver {#winter}

Enregistrez le graphe puis chargez **Graph → Load Hydrology + Winter Biome Demo**. Activez **3D Perspective**. Dans la console, lancez `hiver` pour ajouter une couche hivernale. Observez le contraste de l’eau bleue sur la neige puis comparez avec `automne`.

```image
{"id":"snow","src":"assets/winter.png","alt":"Cours d’eau et lacs bleus sur un relief montagneux enneigé","controls":"minimal"}
```
