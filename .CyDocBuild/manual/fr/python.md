---
id: python
title: Python et entraînement
description: Écrivez un aperçu du terrain et entraînez un petit modèle d’érosion.
section: Guide d’utilisation
parent: automation
order: 6
sourceRevision: 1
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

## Entraîner un modèle d’érosion {#train}

Lancez cet exemple à la racine du projet, avec la CLI dans le PATH. Le script d’entraînement lit directement les échantillons générés et fonctionne sans l’extension Python.

```sh
seedxel-cli dataset --out-dir samples --count 4 --res 128
python python/seedxel_ai/train_surrogate.py --dataset samples --out model.sxnn.json --epochs 3
seedxel-cli infer model.sxnn.json --out prediction.png --seed 9999
```

Vérifiez la présence de `samples/training_patches.bin` avant l’entraînement. Consultez `training_metrics.jsonl` à côté du modèle pour comparer les erreurs d’entraînement et de validation à chaque époque. Ce petit jeu de données sert à découvrir le parcours. Comparez les prédictions à l’érosion sur des terrains inédits avant de les exploiter.
