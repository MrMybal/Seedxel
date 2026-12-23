---
id: exports
title: Exporter une scène
description: Choisissez un format de terrain ou préparez un dossier pour Unreal Engine.
section: Guide d’utilisation
parent: cli
order: 4
sourceRevision: 3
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

## Exporter la scène complète en GLB {#scene}

Pour retrouver les bâtiments, les routes et la végétation dans un même fichier, utilisez **Export GLB** dans la vue 3D de Studio. Cette commande écrit `seedxel_studio_scene.glb`. La commande **Graph → Export GLB 2.0** exporte le terrain seul dans `seedxel_terrain.glb`.

En ligne de commande, ajoutez `--export-glb` au rendu. Remplacez `unified` par le chemin d’un graphe `.sxg` pour exporter votre scène.

```sh
seedxel-cli render-3d unified --out town.png --width 1024 --height 768 --export-glb town.glb
```

Les exemplaires d’une même plante ou d’un même accessoire partagent un maillage. Chaque nœud glTF indique où placer un exemplaire. Pour vérifier les matériaux et les images intégrées, utilisez [`io.inspect_scene_glb`](doc:automation#live).

## Envoyer la ville de démonstration vers Unreal {#unreal}

```sh
seedxel-cli export-ue5 --out-dir district --pcg-dir scatter
```

Cette commande construit elle-même la ville de démonstration. Conservez `district/seedxel_world.sxworld.json` avec ses sous-dossiers. Omettez `--pcg-dir` si vous n’avez pas besoin de la description PCG séparée. Pour un graphe personnalisé, raccordez `game.segment_world` à `game.export_ue5_package` et réglez `output_dir`.

1. Copiez le plugin indépendant **SeedxelUE** dans le dossier `Plugins` du projet Unreal 5.5. Régénérez les fichiers du projet et compilez l’éditeur.
2. Placez un `ASeedxelWorldActor` et indiquez le dossier du quartier dans `WorldPackageDir`. Pour remplacer le GLB d’un prototype fourni dans le paquet, associez un maillage statique à son nom dans `PieceMeshMap`. Sans l’un de ces maillages, le prototype reste invisible.
3. Appelez `USeedxelPackageImporter::ImportPackageToActor`. Consultez le décompte des volumes de collision, des instances de végétation et des objets interactifs. Une nouvelle importation efface les composants générés sur cet acteur.

L’importeur lit une partie des données du paquet. Les descriptions de bâtiments, les fichiers de paysage et les descriptions PCG peuvent nécessiter une configuration complémentaire dans votre projet.

## Suivre les modifications avec Live Link {#live}

Cliquez sur **Live-Link UE5** dans Studio et lancez `Seedxel.LiveLink.Connect` dans la console de l’éditeur Unreal. Le premier `ASeedxelWorldActor` du niveau reçoit les mises à jour. Le plugin en crée un si nécessaire. L’import d’une ville peut bloquer l’éditeur quelques secondes. Lancez `Seedxel.LiveLink.Disconnect` pour arrêter la synchronisation.

**Avant la prochaine mise à jour, déplacez hors de `/Game/SeedxelLive/<acteur>` les ressources que vous souhaitez conserver.** Chaque import remplace les composants générés de l’acteur et supprime les anciennes ressources de ce dossier.
