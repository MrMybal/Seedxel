---
id: troubleshooting
title: Dépannage
description: Identifiez les problèmes de GPU, de shaders, de graphe et d’export.
section: Guide d’utilisation
order: 7
sourceRevision: 2
---

## L’aperçu reste vide {#gpu}

Lancez `seedxel-cli gpu-info`. Si `available` vaut `false`, consultez `init_error` et vérifiez le pilote Vulkan. Un rendu sans fenêtre nécessite aussi un périphérique Vulkan. Si celui-ci est disponible, essayez `seedxel-cli demo --out test.png` dans un dossier accessible en écriture pour isoler le problème.

## Un shader est introuvable {#shaders}

Faites pointer `SEEDXEL_SHADER_DIR` vers le dossier des fichiers `.spv` compilés, dont `terrain_height.comp.spv`. Pour le code Slang compilé à l’exécution, indiquez le chemin de l’exécutable du compilateur dans `SEEDXEL_SLANGC`. Relancez l’application pour prendre en compte ces variables.

## Le calcul échoue ou l’export est inattendu {#output}

- **Opérateur inconnu** — Tapez `ops` dans la console de Studio. Vérifiez que cette compilation fournit les types d’opérateurs du graphe. Les [structures d’un préréglage et d’un graphe](doc:cli#cook) diffèrent.
- **Champ de hauteur absent** — Sélectionnez un nœud qui fournit encore une couche d’altitude, choisissez **Set As Output** puis recalculez avant l’export EXR.
- **PNG inattendu** — La commande d’export d’aperçu de Studio produit une image de couche. Enregistrez le graphe puis utilisez [render-3d](doc:cli#camera) pour une vue en perspective.

## Reprendre un ancien graphe {#upgrade}

Conservez les exports d’origine et recalculez une copie du graphe dans un autre dossier. Les changements apportés à l’érosion, aux rivières et au placement des objets peuvent modifier le résultat à graine identique.

- **Paramètre ou port inconnu** — Consultez `graph.list_operators` dans une [session MCP](doc:automation#discover). Vérifiez les noms dans `params` et les nombres de ports dans `inputs` et `outputs`. La numérotation commence à zéro.
- **Végétation plus dense** — Sur les cartes de plus de 1 024 × 1 024 m, `foliage.ecosystem` augmente le nombre de points candidats selon la surface. Désactivez **Scale With Area** pour conserver le nombre configuré.
- **Import glTF refusé** — Réexportez le modèle au format glTF binaire (`.glb`). Renommer un fichier texte `.gltf` ne le convertit pas.
- **Script refusé** — Pour les nœuds d’entraînement ou de génération, vérifiez les [chemins des scripts et de Python](doc:python#workers).

## L’aide s’ouvre sans navigation {#help}

Restaurez le dossier `Documentation` complet à côté de `bin`, y compris `DocData`. Ouvrez directement `Documentation.html`. Utilisez **Ctrl+K** pour trouver une page et le sélecteur de langue pour passer du français à l’anglais.
