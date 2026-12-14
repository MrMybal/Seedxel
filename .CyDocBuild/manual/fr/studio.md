---
id: studio
title: Travailler dans Studio
description: Modifiez un graphe, choisissez sa sortie et déplacez la caméra.
section: Guide d’utilisation
order: 1
sourceRevision: 2
---

## Ouvrir un graphe {#graph}

Lancez `seedxel-studio`. Choisissez **File → Open Graph (.sxg)…** et sélectionnez [valley.sxg](doc:overview#save). Pour explorer une scène plus vaste, enregistrez d’abord votre travail et choisissez **Graph → Load Unified World Showcase**. Le chargement d’une démo remplace le graphe actif.

```steps
{"items":[{"title":"Retrouver le terrain","body":"Dans **Procedural Graph**, cliquez sur **Auto Layout** si les nœuds se chevauchent. Sélectionnez **AlpineTerrain** dans l’exemple de la vallée.","result":"Le panneau **Inspector** affiche les paramètres du terrain."},{"title":"Essayer une autre graine","body":"Passez la graine de 1337 à 1338. Cliquez sur **Recook** pour recalculer le graphe.","result":"Le relief se déplace. Gardez la même graine pour comparer les autres réglages."},{"title":"Examiner une étape","body":"Sélectionnez un nœud et choisissez **Set As Output** dans l’inspecteur. Répétez l’opération sur le dernier nœud pour réintégrer les étapes suivantes.","result":"L’aperçu correspond désormais à la sortie choisie."}]}
```

**Ctrl+Z** et **Ctrl+Y** parcourent l’historique du graphe. Choisissez **File → Save Graph (.sxg)…** et un nouveau nom pour garder les deux variantes. **F1** ouvre cette page en anglais. Le menu **Help** propose aussi la version française.

## Examiner la scène {#camera}

Activez **3D Perspective** dans **Viewport Preview**. Faites glisser la souris en maintenant le bouton droit pour tourner autour de la scène et utilisez la molette pour zoomer. **Reset Cam** recadre la sortie. Comparez **3D Lit**, **3D Normals** et **3D Depth** pour distinguer l’éclairage, l’orientation des surfaces et la distance. Désactivez **3D Perspective** pour [examiner les couches du terrain](doc:terrain#layers).

## Utiliser la console {#console}

Tapez `help` dans **AI Copilot & MCP Console** et appuyez sur Entrée. Ce panneau reconnaît un ensemble limité de commandes et de noms d’opérateurs. `monde complet` charge une scène, `hiver` ajoute un nœud saisonnier et `ops` liste les opérateurs disponibles. Enregistrez avant de changer de scène.

Le panneau **Wrangle Code Editor** permet d’ajouter des nœuds Slang ou Python. **Apply & Cook** exécute le code modifié. Examinez les graphes et les scripts avant de les ouvrir, car Python utilise les permissions de votre compte.

## Installer et mettre à jour Seedxel {#updates}

Lancez l’installeur hors ligne de votre plateforme, installez le paquet Debian ou extrayez tout le ZIP portable dans un dossier accessible en écriture. Lancez `bin/seedxel-studio`. Gardez `_cyinstall` à côté de `bin`. Déplacez le dossier complet pour transporter une copie portable. Ses réglages se trouvent dans `UserData/config` et son dossier de travail par défaut est `Projects`.

Enregistrez le graphe avant la mise à jour. Choisissez **Help → Check for updates…** ou lancez `CyInstallerUpdate` dans une copie portable. La recherche automatique est désactivée par défaut. Activez-la dans **Help** pour une vérification quotidienne. Les mises à jour en ligne exigent des versions GitHub accessibles publiquement. Si l’accès est privé, utilisez un installeur hors ligne plus récent ou extrayez le nouveau ZIP portable à part et copiez vos dossiers `Projects` et `UserData` une fois Studio fermé.

Studio confirme son démarrage après avoir affiché sa première image. Si une mise à jour empêche le démarrage, suivez la procédure de récupération proposée au prochain lancement. À la fermeture, une copie gérée enregistre les modifications non sauvegardées dans un fichier `Recovery-*.sxg` du dossier des projets. Si vous modifiiez du code dans le panneau Wrangle, cherchez aussi le fichier `.draft.txt` associé.
