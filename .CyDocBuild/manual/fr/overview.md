---
id: overview
title: Votre premier monde
description: Effectuez le rendu d’un quartier, puis enregistrez un graphe de terrain modifiable.
section: Guide d’utilisation
order: 0
sourceRevision: 3
---

Seedxel construit un paysage à partir d’un graphe d’opérations. Chaque nœud reçoit les données des étapes précédentes et produit un résultat, par exemple un champ de hauteur, des points ou un maillage. Dans l’interface, **Cook** désigne le calcul de ce graphe.

Vous utilisez déjà Seedxel ? Consultez la [procédure de mise à jour](doc:studio#updates) avant de reprendre un projet de la version 0.1.0.

## Afficher un quartier {#start}

Utilisez une compilation adaptée à votre système et un pilote Vulkan 1.3. Exécutez les exemples dans un dossier accessible en écriture, avec le dossier `bin` de la compilation dans le PATH. Vous pouvez aussi remplacer `seedxel-cli` par le chemin complet de l’exécutable.

```sh
seedxel-cli gpu-info
seedxel-cli render-3d unified --out town.png --width 1024 --height 768
```

Vérifiez que le premier résultat indique `true` pour `available`. Ouvrez `town.png` et suivez le réseau routier des habitations jusqu’aux collines. L’image ci-dessous provient de la version 0.1.0. Les versions plus récentes peuvent produire [un relief et une végétation différents à graine identique](doc:troubleshooting#upgrade).

```image
{"id":"district","src":"assets/unified.png","alt":"Vue en perspective du réseau routier, des maisons et des arbres autour d’un lac dans le monde unifié","controls":"minimal"}
```

## Garder une version modifiable {#save}

```sh
seedxel-cli demo --graph valley.sxg --out terrain.png
```

Cette commande crée **un autre graphe, plus simple**, pour expérimenter sur le terrain. Le PNG montre un aperçu en deux dimensions. Le fichier `.sxg` conserve les nœuds, les liaisons et les paramètres. Ouvrez-le dans [Studio](doc:studio#graph) ou [affichez ses couches](doc:cli#cook) sans ouvrir de fenêtre.

## Choisir un parcours {#next}

- [Sculpter une vallée et étudier ses pentes](doc:terrain#brush).
- [Simuler une crue](doc:terrain#flood) ou [exporter des tuiles de terrain voisines](doc:terrain#tiles).
- [Construire un quartier](doc:city#buildings) et [faire pousser une forêt](doc:city#forest).
- [Déclencher une explosion](doc:destruction#blast) et [rejouer l’effondrement](doc:studio#timeline).
- [Exporter les altitudes, les routes ou un paquet pour un jeu](doc:exports#formats).
- [Piloter une session par MCP](doc:automation#session) ou [en Python](doc:python#preview).
- [Résoudre un problème d’aperçu ou de calcul](doc:troubleshooting#gpu).
