# Seedxel 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [Instructions de compilation](README.fr.md#installation)

Cette version source comprend l’éditeur de bureau, l’application en ligne de commande et une extension Python facultative. Le descripteur Unreal du plugin indépendant SeedxelUE 0.1.0 indique le statut **Bêta**.

## Fonctionnalités

- Modifiez et enregistrez les graphes de nœuds, comparez les masques de terrain et examinez les vues 3D avec éclairage, normales ou profondeur.
- Simulez l’érosion et le drainage, placez des routes, assemblez des quartiers et générez de la végétation. Cinq préréglages dans [assets/presets](assets/presets) illustrent les sous-graphes réutilisables.
- Exportez des cartes EXR en virgule flottante, des maillages GLB ou un dossier de monde Unreal. Utilisez une session MCP persistante ou Python pour exécuter un graphe plusieurs fois.
- Consultez le [manuel hors ligne](Documentation/Documentation.html#/fr/overview) en anglais ou en français. Dans Studio, F1 ouvre le guide du graphe.

## Limites

- Le rendu 3D hors écran nécessite Vulkan. Gardez le dossier des shaders accessible après avoir déplacé une compilation.
- La console de Studio reconnaît un vocabulaire défini. Tapez `help` pour voir les commandes disponibles.
- La commande `export-ue5` démarre avec la ville de démonstration. Pour les autres scènes, utilisez le nœud d’export du graphe. L’importeur Unreal gère les instances de végétation, les volumes de collision simplifiés et les points d’interaction. L’assemblage complet du paysage et des bâtiments dépend du projet.

[Signalez un problème](https://github.com/MrMybal/Seedxel/issues) en précisant la plateforme, les étapes et le résultat attendu.
