---
id: studio
title: Travailler dans Studio
description: Modifiez un graphe, choisissez sa sortie et déplacez la caméra.
section: Guide d’utilisation
order: 1
sourceRevision: 4
---

## Ouvrir un graphe {#graph}

Lancez `seedxel-studio`. Choisissez **File → Open Graph (.sxg)…** et sélectionnez [valley.sxg](doc:overview#save). Pour explorer une scène plus vaste, enregistrez d’abord votre travail et choisissez **Graph → Load Unified World Showcase**. Le chargement d’une démo remplace le graphe actif.

```steps
{"items":[{"title":"Retrouver le terrain","body":"Dans **Procedural Graph**, cliquez sur **Auto Layout** si les nœuds se chevauchent. Sélectionnez **AlpineTerrain** dans l’exemple de la vallée.","result":"Le panneau **Inspector** affiche les paramètres du terrain."},{"title":"Essayer une autre graine","body":"Passez la graine de 1337 à 1338. Cliquez sur **Recook** pour recalculer le graphe.","result":"Le relief se déplace. Gardez la même graine pour comparer les autres réglages."},{"title":"Examiner une étape","body":"Sélectionnez un nœud et choisissez **Set As Output** dans l’inspecteur. Répétez l’opération sur le dernier nœud pour réintégrer les étapes suivantes.","result":"L’aperçu correspond désormais à la sortie choisie."}]}
```

**Ctrl+Z** et **Ctrl+Y** parcourent l’historique du graphe. Choisissez **File → Save Graph (.sxg)…** et un nouveau nom pour garder les deux variantes. **F1** ouvre cette page en anglais. Le menu **Help** propose aussi la version française.

Studio vous prévient avant de fermer un graphe non enregistré. Vous pouvez aussi ouvrir un graphe en indiquant son chemin : `seedxel-studio valley.sxg`.

## Examiner la scène {#camera}

Activez **3D Perspective** dans **Viewport Preview**. Faites glisser la souris en maintenant le bouton droit pour tourner autour de la scène ou le bouton central pour vous déplacer, et utilisez la molette pour zoomer. **Reset Cam** recadre la sortie. Comparez **3D Lit**, **3D Normals** et **3D Depth** pour distinguer l’éclairage, l’orientation des surfaces et la distance. Désactivez **3D Perspective** pour [examiner les couches du terrain](doc:terrain#layers).

Augmentez **Section (m)** pour masquer tout ce qui dépasse cette hauteur et voir l’intérieur des pièces. La hauteur se compte depuis le rez-de-chaussée du bâtiment le plus proche du centre de la vue. Revenez à `off` pour refermer les bâtiments. **Wind** fait plier les arbres et les plantes, et **Animate** les garde en mouvement. Ces deux réglages demandent le moteur de rendu natif ou Cyveyl en mode raster.

## Peindre des zones et tracer des routes {#paint}

Ouvrez **Paint** et activez **3D Perspective**. Choisissez un quartier, **Forest**, **Water**, **Raise** ou **Lower**, réglez le rayon et faites glisser le bouton gauche sur le terrain. Seedxel ajoute le nœud d’édition à votre graphe. **Draw Road** place un point par clic. **Remove last** retire le dernier trait ou point, et **Orbit** range l’outil.

## Rejouer une destruction {#timeline}

Choisissez un [nœud de destruction](doc:destruction) comme sortie et ouvrez **Destruction Timeline**. Appuyez sur **Play**, avancez image par image ou déplacez le curseur. La vue 3D montre les morceaux à cet instant. L’animation exportée ne change pas.

## Utiliser la console {#console}

Tapez `help` dans **AI Copilot & MCP Console** et appuyez sur Entrée. Ce panneau reconnaît un ensemble limité de commandes et de noms d’opérateurs. `monde complet` charge une scène, `hiver` ajoute un nœud saisonnier et `ops` liste les opérateurs disponibles. Enregistrez avant de changer de scène.

Le panneau **Wrangle Code Editor** permet d’ajouter des nœuds Slang ou Python. **Apply & Cook** exécute le code modifié. Examinez les graphes et les scripts avant de les ouvrir, car Python utilise les permissions de votre compte.

## Installer et mettre à jour Seedxel {#updates}

Lancez l’installeur hors ligne de votre plateforme, installez le paquet Debian ou extrayez tout le ZIP portable dans un dossier accessible en écriture. Lancez `bin/seedxel-studio`. Gardez `_cyinstall` à côté de `bin`. Déplacez le dossier complet pour transporter une copie portable. Ses réglages se trouvent dans `UserData/config` et son dossier de travail par défaut est `Projects`.

Enregistrez le graphe avant la mise à jour. Choisissez **Help → Check for updates…** ou lancez `CyInstallerUpdate` dans une copie portable. La recherche automatique est désactivée par défaut. Activez-la dans **Help** pour une vérification quotidienne. Les mises à jour en ligne exigent des versions GitHub accessibles publiquement. Si l’accès est privé, utilisez un installeur hors ligne plus récent ou extrayez le nouveau ZIP portable à part et copiez vos dossiers `Projects` et `UserData` une fois Studio fermé.

**Passer de la version 0.1.0 à la 0.2.0** — Si vous utilisez le paquet Debian, installez le nouveau fichier `.deb` avec le gestionnaire de paquets. Pour une installation hors ligne, fermez Studio et utilisez le programme d’installation de votre plateforme. Dans tous les cas, conservez vos exports et [vérifiez les anciens graphes](doc:troubleshooting#upgrade) avant de les recalculer.

Studio confirme son démarrage après avoir affiché sa première image. Si une mise à jour empêche le démarrage, suivez la procédure de récupération proposée au prochain lancement. À la fermeture, une copie gérée enregistre les modifications non sauvegardées dans un fichier `Recovery-*.sxg` du dossier des projets. Si vous modifiiez du code dans le panneau Wrangle, cherchez aussi le fichier `.draft.txt` associé.
