---
id: automation
title: Automatiser une session
description: Découvrez les paramètres des opérateurs et conservez un graphe en mémoire avec MCP.
section: Guide d’utilisation
order: 5
sourceRevision: 1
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
