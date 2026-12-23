---
id: automation
title: Automatiser une session
description: Découvrez les paramètres des opérateurs et conservez un graphe en mémoire avec MCP.
section: Guide d’utilisation
order: 5
sourceRevision: 4
---

## Explorer les opérations {#discover}

Lancez `seedxel-cli describe` pour obtenir les opérations et le schéma de leurs arguments. Pour examiner les types de nœuds, créez un fichier UTF-8 nommé `args.json` contenant uniquement `{}`. Exécutez ensuite

```sh
seedxel-cli invoke graph.list_operators args.json
```

Repérez `terrain.generate_gpu` et consultez les noms et valeurs par défaut dans `params`. L’**opération** `graph.add_node` modifie un graphe. L’**opérateur** `terrain.generate_gpu` identifie un type de nœud dans ce graphe.

## Conserver les modifications entre deux appels {#session}

Chaque processus `invoke` démarre avec son propre graphe de démonstration. Pour conserver les modifications, configurez un client MCP local de confiance. Indiquez le chemin absolu de `seedxel-cli`, l’unique argument `mcp` et le transport **stdio**. Réservez la sortie standard aux messages du protocole.

1. Appelez `graph.get` avec `{}`. Repérez l’identifiant du générateur de terrain.
2. Appelez `graph.set_param` pour modifier la graine. Pour le nœud 1, utilisez `{"node_id":1,"param":"seed","value":1338}`. Adaptez l’identifiant au résultat précédent.
3. Appelez `graph.cook` avec `{}` pour calculer la sortie. Vérifiez la valeur de `ok` puis rappelez `graph.get` pour récupérer le graphe modifié avant de fermer la session.

Utilisez un dossier de travail dédié. La session peut écrire des exports et exécuter le code des graphes. Chargez uniquement des graphes de confiance et limitez l’accès du client aux fichiers nécessaires.

Pour piloter un graphe dans un script, consultez les [sessions Python](doc:python#preview).

## Modifier un monde avec un agent {#world}

Conservez l’objet renvoyé par `graph.get` avant de remplacer un graphe. Pour le restaurer, passez cet objet dans l’argument `graph` de `graph.load_json`. Effectuez les appels suivants dans la même session en remplaçant les identifiants d’exemple par ceux des résultats.

1. Appelez `graph.reset` avec `{"scene":"unified"}` et conservez `output_node`. La scène comprend strates rocheuses, cascades, routes, voies ferrées, quartiers, règles de construction et terres agricoles.
2. Appelez `graph.add_node` avec `{"type":"edit.paint_zone_mask","params":{"strokes_json":[{"x":420,"z":460,"radius":45,"zone":"Park","strength":1}]}}`. Le nouveau nœud devient la sortie.
3. Reliez la sortie précédente au nouveau nœud avec `graph.connect` et `{"from_node":18,"to_node":19}`. Lancez `graph.cook` et vérifiez `metadata.paint_strokes_applied`. Pour tracer une route, recommencez avec `edit.draw_road_spline` et un tableau `points_json` d’objets contenant `x` et `z`.
4. Appelez `graph.render_3d_view` avec `{"path":"night.png","time_of_day":2,"rain_wetness":0.5}`. Examinez `backend`, `cyveyl_mode` et `used_camera`. Vérifiez les moteurs disponibles avec `gpu.info`. Pour régler la cible et la distance à la main, passez `auto_frame` à `false`.
5. Appelez `graph.set_output` avec `{"node_id":18}` pour revenir à la branche précédente. Passez `target_node` au calcul ou au rendu pour évaluer une autre branche ponctuellement.

Pour débrancher le nœud ajouté à l’étape 2, appelez `graph.disconnect` avec `{"to_node":19,"to_port":0}`. Pour supprimer ce nœud et ses liaisons, appelez `graph.remove_node` avec `{"node_id":19}`. Vérifiez la nouvelle sortie dans `output_node`.

Pour afficher les pièces, ajoutez `"section_height_m":2` aux arguments de rendu de l’étape 4. Remettez la valeur à zéro pour retrouver les toits. Avec le moteur natif, réglez `wind_strength` de 0 à 2 et faites varier `wind_time_s` entre les rendus pour animer la végétation.

Consultez `graph.list_operators` pour retrouver les paramètres de `city.assemble_modular_kit`, `foliage.generate_tree_mesh`, `mat.generate_pbr_textures`, `sim.fluid_3d_eulerian`, `sim.crowd_and_traffic` et `physics.material_fracture`. Reliez `physics.export_destruction_anim` à une scène de destruction simulée pour produire un fichier USD et des textures d’animation de sommets. Les métadonnées du calcul indiquent les chemins des fichiers.

Pour examiner une grande ville sans tout lire, appelez `city.summary`, puis `city.list_buildings` page par page et `city.get_building` pour un bâtiment. Après une destruction, utilisez de la même façon `destruction.summary`, `destruction.list_pieces` et `destruction.get_frames`. Annulez une modification avec `graph.undo` et rétablissez-la avec `graph.redo`.

## Publier une scène en local {#live}

Appelez `io.export_scene_glb` avec `{"path":"town.glb"}` pour exporter la scène complète. Passez le même chemin à `io.inspect_scene_glb` pour vérifier les noms des matériaux et le nombre d’images intégrées avant l’import. Pour avertir Unreal, lancez `live_link.control` avec `{"action":"start"}`, connectez le plugin à `127.0.0.1:47821` puis appelez le même outil avec `{"action":"poll"}`. Ajoutez `"publish":true` aux arguments de l’export. Vérifiez `delivered` et `revision`. La session traite les demandes entrantes lors de la consultation ou de la publication. Fermez la connexion avec `{"action":"stop"}`.

Avant de publier une nouvelle scène, [mettez de côté les ressources Unreal à conserver](doc:exports#live).
