---
id: destruction
title: Détruire des bâtiments
description: Choisissez où et quand un bâtiment casse, puis exportez l’effondrement.
section: Guide d’utilisation
parent: studio
order: 5
sourceRevision: 1
---

## Casser un bâtiment {#blast}

1. Chargez un graphe de ville. Ajoutez **Physics → physics.fracture_and_destroy** après le dernier nœud de la ville et reliez-le.
2. Réglez **Target Building Index**. Le nœud remplace ce bâtiment par ses propres murs, planchers, escaliers, cloisons, vitres et meubles, chacun dans sa matière.
3. Mettez **Impact Point** sur `relative`. **Impact X**, **Y** et **Z** vont alors de 0 à 1 selon la largeur, la hauteur et la profondeur du bâtiment ; Z = 1 correspond au côté rue.
4. Calculez. L’image 0 montre le bâtiment au repos. Les suivantes défilent à 60 images par seconde.

Les gravats retombent sur votre terrain. Reliez un second nœud pour détruire un autre bâtiment : les premières ruines restent en place.

## Choisir la cause {#events}

**Event** définit ce qui se passe. L’unité d’**Event Magnitude** en dépend.

- `blast` et `impact` repoussent les morceaux selon **Blast Impulse**. Un impact peut suivre une direction.
- `collapse` retire les murs porteurs d’un étage dans **Event Radius**, comme une démolition.
- `earthquake` secoue le bâtiment. L’intensité est l’accélération maximale en g.
- `fire` se propage depuis l’événement et affaiblit ce qu’il brûle. Le temps est accéléré pour tenir dans la simulation.
- `flood` pousse les étages bas. L’intensité est la hauteur d’eau en mètres.

Ajoutez des événements datés dans **More Events (JSON)**. Celui-ci déclenche une seconde charge une demi-seconde plus tard :

```json
[{"kind": "blast", "relative": [0.5, 0.1, 1.0], "radius_m": 8, "magnitude": 200000, "time_s": 0.5}]
```

## Maîtriser l’effondrement {#collapse}

Quand un mur disparaît, sa charge passe à ses voisins. Les liaisons surchargées cèdent quelques images plus tard. Baissez **Safety Factor** pour un bâtiment fragile, ou mettez **Progressive Collapse** à 0 pour ne garder que les dégâts directs. **Neighbour Radius** inclut les bâtiments voisins.

Lisez le résultat dans les métadonnées : `loose_pieces`, `released_by_overload` et `remaining_height_m`. Si `refractures_refused` n’est pas nul, augmentez **Max Re-Fractures** pour laisser davantage de morceaux se briser en tombant.

## Coucher des arbres {#trees}

Ajoutez `physics.topple_trees` après un nœud de végétation. `storm` couche les arbres dans le sens du vent ; `blast` les repousse loin des explosions du nœud de destruction qui précède.

## Ajouter la poussière et la fumée {#dust}

Ajoutez `physics.destruction_dust` après la destruction. La poussière se lève là où les morceaux heurtent quelque chose et là où les charges explosent ; les incendies donnent de la fumée. Renseignez **Output File Prefix** pour écrire un atlas de texture volumique par image, avec un fichier JSON qui donne la taille et la position de la grille. La vue 3D n’affiche pas de volume translucide. Réglez **Preview Time** pour voir le contour d’un instant sous forme de surface pleine, puis remettez -1 avant d’exporter le maillage.

## Exporter l’animation {#export}

`physics.export_destruction_anim` écrit un fichier USD animé et un ensemble de textures d’animation de sommets pour Unreal Engine.
