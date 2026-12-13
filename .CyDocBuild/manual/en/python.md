---
id: python
title: Python and training
description: Write a terrain preview and train a small erosion model.
section: User guide
parent: automation
order: 6
revision: 1
---

## Create a preview {#preview}

Use the same Python version as the extension build. Add the build’s `python` directory to `PYTHONPATH`. The module file should be named `seedxel` with a platform-specific suffix.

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

Open `height.png` to see the elevation map. `session.graph_json()` returns the editable graph as text and `session.load_graph_json(text)` restores it. With NumPy installed, `session.heightfield_array("height")` exposes a read-only float array indexed by row and column. Make a copy before writing to it.

## Train an erosion model {#train}

Run this example at the project root with the CLI on PATH. The trainer reads the generated samples directly and does not require the Python extension.

```sh
seedxel-cli dataset --out-dir samples --count 4 --res 128
python python/seedxel_ai/train_surrogate.py --dataset samples --out model.sxnn.json --epochs 3
seedxel-cli infer model.sxnn.json --out prediction.png --seed 9999
```

Check for `samples/training_patches.bin` before training. Read `training_metrics.jsonl` beside the model to compare training and validation errors by epoch. This small run demonstrates the workflow. Compare predictions with erosion on new terrain before relying on them.
