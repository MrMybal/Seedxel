---
id: city
title: Construire une ville et une forêt
description: Tracez les rues, aménagez les bâtiments et faites pousser une forêt autour.
section: Guide d’utilisation
parent: studio
order: 3
sourceRevision: 3
---

## Tracer les rues {#streets}

1. Enchaînez **roads.generate_network**, **roads.grade_terrain** et **roads.generate_intersections** après votre terrain.
2. Réglez **Drive Side** sur `right` ou `left`. Les croisements de grands axes reçoivent des feux, les autres des stops ou des cédez-le-passage, et l’anneau est prioritaire dans les ronds-points.
3. Ajoutez **roads.to_mesh** pour voir les passages piétons et les lignes d’arrêt.

Pour ajouter une rue à la main, utilisez `edit.draw_road_spline`. Elle se raccorde aux routes qu’elle croise et franchit l’eau par un pont.

## Faire pousser les bâtiments {#buildings}

Reliez **city.generate_buildings** après le terrain nivelé. Les quartiers décident de la densité, de la richesse et de l’époque des façades.

- **Year** montre la ville à une date passée. Une année plus tardive garde tous les bâtiments d’une année antérieure.
- **Max Lot Slope** laisse vides les terrains trop pentus. **Level Lots** taille le sol au niveau de chaque porte d’entrée et ajoute des murs de soutènement.
- **Basements**, **Attics** et **Parking Lots** activent ou retirent les caves, les combles et les parkings.

Peignez `Commercial`, `Historic` ou une autre zone avec `edit.paint_zone_mask` avant ce nœud pour choisir l’emplacement des quartiers. Les coups `Density` les rendent plus denses.

## Entrer dans les bâtiments {#interiors}

Chaque bâtiment a des pièces, des portes, des escaliers et des meubles. Les grands plans sont divisés en appartements ou en bureaux, et les immeubles hauts ont des ascenseurs. Ajoutez **nav.build_city_graph** pour que les personnages puissent rejoindre chaque pièce depuis la rue.

**city.to_mesh** dessine aussi les intérieurs. Au-delà de **Max Triangles**, il retire les meubles, puis les revêtements de sol, puis les intérieurs. La métadonnée `city_mesh_left_out` indique ce qui manque. Mettez la limite à 0 pour tout garder.

## Faire pousser une forêt {#forest}

Ajoutez **foliage.forest** après les routes ou les bâtiments. **Years** fixe l’âge de la forêt : les bouleaux et les pins pionniers arrivent d’abord, les chênes et les érables ensuite. Le mélange dépend de l’altitude, de la pente et de l’humidité. **Storms** et **Dead Wood** laissent des arbres morts, des troncs au sol et des souches. **Walking Trails** trace des sentiers depuis les routes.

Dans l’aperçu du terrain, repérez les essences par leur couleur. Comparez deux valeurs de **Years** en conservant la même graine. Les arbustes, les rochers et le bois mort apparaissent aussi dans l’aperçu.

Pour un couvert plus léger, sans cette évolution, utilisez **foliage.ecosystem**. Si la surface de la carte dépasse celle d’un carré de 1 024 m de côté, **Scale With Area** augmente le nombre de points candidats. Désactivez cette option pour conserver le même nombre de candidats quand vous agrandissez la carte.
