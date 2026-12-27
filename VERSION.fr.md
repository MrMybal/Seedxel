# Seedxel 0.2.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [Installation](README.fr.md#installation)

[Télécharger pour Windows ou Linux x64](https://github.com/MrMybal/Seedxel/releases/tag/v0.2.0) · [Journal complet](CHANGELOG.md)

## Nouveautés

- Explorez les immeubles en coupe, aménagez les carrefours et suivez la croissance d’une [forêt](Documentation/Documentation.html#/fr/city/forest). L’aperçu distingue les essences et affiche aussi les arbustes, les rochers et le bois mort.
- [Programmez une explosion](Documentation/Documentation.html#/fr/destruction/blast) et examinez la chute des étages image par image. MCP et Python permettent aussi de parcourir les bâtiments et les étapes de destruction.
- Le calcul du terrain et des aperçus sur CPU ainsi que la préparation des scènes Cyveyl utilisent plusieurs cœurs. Cyveyl peut reprendre le rendu après une réinitialisation du pilote.
- Les sous-graphes `.sxa` se recalculent si un fichier d’entrée change ou si un export est supprimé. Les tuiles peuvent être enregistrées dans un chemin accentué.

## Mise à jour depuis la version 0.1.0

Sauvegardez vos graphes et vos exports. Dans Studio, choisissez **Help → Check for updates…**. Consultez le [guide de mise à jour et de récupération](Documentation/Documentation.html#/fr/studio/updates) pour une copie portable ou une installation hors ligne.

[Recalculez une copie](Documentation/Documentation.html#/fr/troubleshooting/upgrade) dans un nouveau dossier. À graine identique, l’érosion, les cours d’eau et la position des objets peuvent changer. Pour les [terrains en tuiles](Documentation/Documentation.html#/fr/terrain/tiles), fixez la plage d’entrée de chaque nœud `terrain.remap`. Pour importer un modèle glTF, exportez-le au format binaire `.glb`.

Le SDK fourni cible CPython 3.12 x64. Le [plugin SeedxelUE](https://github.com/MrMybal/Seedxel/tree/v0.2.0/integrations/unreal_plugin) reste indépendant et en bêta. Déplacez les ressources à conserver hors de `/Game/SeedxelLive/<actor>` avant la prochaine synchronisation Live Link.

## Limites

- Le rendu 3D hors écran nécessite Vulkan. Gardez le dossier des shaders accessible après avoir déplacé une compilation.
- La console de Studio reconnaît un vocabulaire défini. Tapez `help` pour voir les commandes disponibles.
- La commande `export-ue5` démarre avec la ville de démonstration. Pour les autres scènes, utilisez le nœud d’export du graphe. L’importeur Unreal gère les instances de végétation, les volumes de collision simplifiés et les points d’interaction. L’assemblage complet du paysage et des bâtiments dépend du projet.

[Signalez un problème](https://github.com/MrMybal/Seedxel/issues) en précisant la plateforme, les étapes et le résultat attendu.
