---
id: python
title: Python and training
description: Write a terrain preview and train a small erosion model.
section: User guide
parent: automation
order: 6
revision: 3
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

## Use the MCP operations in Python {#operations}

Continue with the session above. The SDK calls the same operations in process. `describe()` returns their schemas and `invoke()` returns a Python object.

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

If you already use `session.render_3d_view()`, it still returns JSON text and accepts the extra render options as keywords. See [agent editing](doc:automation#world) for branching and Live Link.

## Train an erosion model {#train}

Run this example at the project root with the CLI on PATH. The trainer reads the generated samples directly and does not require the Python extension.

```sh
seedxel-cli dataset --out-dir samples --count 4 --res 128
python python/seedxel_ai/train_surrogate.py --dataset samples --out model.sxnn.json --epochs 3
seedxel-cli infer model.sxnn.json --out prediction.png --seed 9999
```

Check for `samples/training_patches.bin` before training. Read `training_metrics.jsonl` beside the model to compare training and validation errors by epoch. This small run demonstrates the workflow. Compare predictions with erosion on new terrain before relying on them.

## Use a local worker {#workers}

Leave `worker_script`, `trainer_script` and `python_exe` at their defaults to use the shipped scripts and the Python found on the machine. A graph can only choose a Python found in PATH or registered on the machine, and a script shipped with Seedxel. To allow others, set `SEEDXEL_PYTHON` to an interpreter and `SEEDXEL_SCRIPT_DIRS` to a list of folders separated like PATH. `timeout_s` stops a worker that takes too long. Only run trusted scripts and models. Connect `ai.generate_dataset` to `ai.train_external` and set `model_out` to a writable `.sxnn.json` path. Use the resulting path as `model_path` on `ai.neural_infer` connected to a terrain. Training uses PyTorch when available and linear regression otherwise. Optional `onnx_out` needs the PyTorch ONNX exporter.

The `ai.generative_bridge` node reports the actual backend in `metadata.genai_backend` and details in `genai_notes`. For `heightfield_superres`, use `onnx_external` with a connected heightfield, NumPy, ONNX Runtime and OpenEXR 3.3+. The model must accept a single float32 tensor of shape `[1, 1, H, W]` and return a height map scaled by `scale_factor`. The terrain trainer exports a feature predictor with a different input shape.

For `mesh_asset_gen` or `texture_pbr_gen`, choose `python_worker` for local generation or `http_local` for a compatible service providing `/generate_glb` or `/sdapi/v1/txt2img`. If a worker cannot produce a result, check the reported fallback before using the output.
