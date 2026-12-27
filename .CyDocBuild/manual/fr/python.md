---
id: python
title: Python et entraînement
description: Écrivez un aperçu du terrain et entraînez un petit modèle d’érosion.
section: Guide d’utilisation
parent: automation
order: 6
sourceRevision: 5
---

## Créer un aperçu {#preview}

Utilisez la version de Python qui a servi à compiler l’extension. Ajoutez le dossier `python` de la compilation au `PYTHONPATH`. Le fichier du module porte le nom `seedxel` suivi d’un suffixe propre à la plateforme.

```python
import json
import seedxel

session = seedxel.Session()
if not session.init_gpu():
    raise RuntimeError(session.gpu_info_json())
session.create_demo_graph()
report = json.loads(session.cook_json())
if not report["ok"]:
    raise RuntimeError(report)
print(session.render_preview("height.png", viz_mode=1))
```

Ouvrez `height.png` pour voir la carte d’altitude. `session.graph_json()` renvoie le graphe modifiable sous forme de texte et `session.load_graph_json(text)` le restaure. Avec NumPy, `session.heightfield_array("height")` expose un tableau de flottants en lecture seule, indexé par ligne et colonne. Faites une copie avant de le modifier.

## Utiliser les opérations MCP en Python {#operations}

Reprenez la session précédente. Le SDK appelle les mêmes opérations dans le processus Python. `describe()` renvoie leurs schémas et `invoke()` renvoie un objet Python.

```python
session.create_unified_world_demo_graph()
tools = session.describe()
operators = session.invoke("graph.list_operators")["operators"]
report = session.invoke("graph.cook")
if not report["ok"]:
    raise RuntimeError(report["error"])
print(report["city"]["districts"], report["curves"]["rail"])
view = session.invoke("graph.render_3d_view", {
    "path": "sunset.png", "backend": "native", "time_of_day": 1,
    "rain_wetness": 0.4, "terrain_stride": 2
})
print(view["backend"], view["used_camera"])
```

Si vous utilisez déjà `session.render_3d_view()`, cette méthode renvoie toujours le résultat en texte JSON et accepte les nouveaux réglages par arguments nommés. Consultez le [guide des agents](doc:automation#world) pour les branches et Live Link.

## Entraîner un modèle d’érosion {#train}

Lancez cet exemple à la racine du projet, avec la CLI dans le PATH. Le script d’entraînement lit directement les échantillons générés et fonctionne sans l’extension Python.

```sh
seedxel-cli dataset --out-dir samples --count 4 --res 128
python python/seedxel_ai/train_surrogate.py --dataset samples --out model.sxnn.json --epochs 3
seedxel-cli infer model.sxnn.json --out prediction.png --seed 9999
```

Vérifiez la présence de `samples/training_patches.bin` avant l’entraînement. Consultez `training_metrics.jsonl` à côté du modèle pour comparer les erreurs d’entraînement et de validation à chaque époque. Ce petit jeu de données sert à découvrir le parcours. Comparez les prédictions à l’érosion sur des terrains inédits avant de les exploiter.

## Modifier les altitudes dans Studio {#wrangle}

Dans le **Wrangle Code Editor**, choisissez Python sur un terrain. Pour relever de deux mètres chaque point sous le niveau zéro, appliquez ce script avec **Apply & Cook**.

```python
for i, elevation in enumerate(heights):
    if elevation < 0:
        heights[i] = elevation + 2.0
```

Le nœud `python.wrangle` attend exactement `width * height` valeurs. Si le calcul échoue sur ce contrôle, vérifiez que le script modifie les valeurs sur place et ne supprime ni n’ajoute de point.

## Utiliser un script local {#workers}

Les nœuds `ai.train_external` et `ai.generative_bridge` utilisent par défaut les scripts fournis et un interpréteur détecté sur la machine. Si vous obtenez `python_exe is not an allowed interpreter` ou `Script not allowed`, fermez Seedxel et vérifiez les variables d’environnement avant de le relancer.

- Pour utiliser un autre interpréteur, indiquez le chemin absolu de son exécutable dans `SEEDXEL_PYTHON`. Si le graphe fixe `python_exe`, videz ce champ pour utiliser l’interpréteur configuré.
- Pour utiliser votre propre script, ajoutez le chemin absolu du dossier contenant le fichier `.py` à `SEEDXEL_SCRIPT_DIRS`. Séparez les dossiers comme dans le PATH. Indiquez le nom du fichier dans `worker_script` ou `trainer_script`.

Le paramètre `timeout_s` limite la durée du calcul. Ces réglages concernent les scripts externes. Le nœud `python.wrangle` exécute directement le code du graphe. Utilisez uniquement des graphes, des scripts et des modèles de confiance.

Reliez `ai.generate_dataset` à `ai.train_external` et indiquez dans `model_out` un chemin accessible en écriture pour le fichier `.sxnn.json`. Passez ce chemin dans `model_path` sur un nœud `ai.neural_infer` relié à un terrain. L’entraînement utilise PyTorch si disponible et une régression linéaire sinon. L’option `onnx_out` nécessite l’exporteur ONNX de PyTorch.

Le nœud `ai.generative_bridge` indique le moteur utilisé dans `metadata.genai_backend` et les détails dans `genai_notes`. Pour `heightfield_superres`, choisissez `onnx_external`, reliez un champ de hauteur et installez NumPy, ONNX Runtime et OpenEXR 3.3 ou ultérieur. Le modèle doit accepter un seul tenseur float32 de forme `[1, 1, H, W]` et produire une carte agrandie selon `scale_factor`. Le modèle issu de l’entraînement sur les échantillons de terrain utilise un autre format d’entrée.

Pour `mesh_asset_gen` ou `texture_pbr_gen`, choisissez `python_worker` pour la génération locale ou `http_local` pour un service compatible avec `/generate_glb` ou `/sdapi/v1/txt2img`. Si le script échoue, vérifiez quel générateur de secours a produit le résultat avant de l’utiliser.
