---
id: exports
title: Exporter une scène
description: Choisissez un format de terrain ou préparez un dossier pour Unreal Engine.
section: Guide d’utilisation
parent: cli
order: 4
sourceRevision: 2
---

## Choisir les données à conserver {#formats}

```sh
seedxel-cli demo --out terrain.png --exr height.exr --glb ground.glb
seedxel-cli world-demo --out world.png --roads-glb roads.glb
seedxel-cli city-demo --out city.png --city-glb city.glb --ruins-glb ruins.glb
```

- **PNG** conserve une image de contrôle. Choisissez [render-3d](doc:cli#camera) pour une vue en perspective.
- **EXR** conserve les altitudes en virgule flottante sur 32 bits. Choisissez ce format si l’outil cible a besoin des valeurs du relief.
- **GLB** transporte la géométrie. La première commande triangule le terrain. Les options de voirie et de ville produisent des maillages distincts pour ces éléments.

Pour un graphe existant, utilisez `seedxel-cli cook valley.sxg --exr valley.exr --glb valley.glb`. Dans Studio, les commandes d’export du menu **Graph** utilisent des noms fixes dans le dossier de travail. Déplacez l’export précédent avant de recommencer.

## Envoyer la ville de démonstration vers Unreal {#unreal}

```sh
seedxel-cli export-ue5 --out-dir district --pcg-dir scatter
```

Cette commande construit elle-même la ville de démonstration. Conservez `district/seedxel_world.sxworld.json` avec ses sous-dossiers. Omettez `--pcg-dir` si vous n’avez pas besoin de la description PCG séparée. Pour un graphe personnalisé, raccordez `game.segment_world` à `game.export_ue5_package` et réglez `output_dir`.

1. Copiez le plugin indépendant **SeedxelUE** dans le dossier `Plugins` du projet Unreal 5.5. Régénérez les fichiers du projet et compilez l’éditeur.
2. Placez un `ASeedxelWorldActor`. Indiquez le dossier du quartier dans `WorldPackageDir` et associez les maillages statiques aux noms des prototypes dans `PieceMeshMap`.
3. Appelez `USeedxelPackageImporter::ImportPackageToActor`. Consultez le décompte des volumes de collision, des instances de végétation et des objets interactifs. Une nouvelle importation efface les composants générés sur cet acteur.

Pour suivre une scène pendant que vous la modifiez, démarrez Live Link dans Studio et lancez `Seedxel.LiveLink.Connect` dans la console de l’éditeur Unreal. Chaque mise à jour remplace la précédente sur l’acteur. Ses assets vont dans `/Game/SeedxelLive/<acteur>` et la mise à jour suivante les supprime : déplacez ceux que vous voulez garder. L’import d’une ville bloque l’éditeur quelques secondes.

L’importeur lit une partie des données du paquet. Les descriptions de bâtiments, les fichiers de paysage et les descriptions PCG peuvent nécessiter une configuration complémentaire dans votre projet.
