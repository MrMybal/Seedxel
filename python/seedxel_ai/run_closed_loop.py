#!/usr/bin/env python3
"""
Seedxel End-to-End Closed-Loop AI Demo:
  1. Generate a synthetic paired GPU terrain+erosion dataset via `seedxel` (C++20/Vulkan/Slang)
  2. Train a Neural Erosion Surrogate model (.sxnn.json)
  3. Load the trained model straight back into Seedxel's native `ai.neural_infer` C++ node
  4. Run inference on an unseen terrain seed and render a PNG preview!
"""

import json
import os
import subprocess
import sys

import seedxel


def main():
    work_dir = os.path.abspath("seedxel_closed_loop_demo")
    ds_dir = os.path.join(work_dir, "dataset")
    model_path = os.path.join(work_dir, "erosion_surrogate.sxnn.json")
    preview_path = os.path.join(work_dir, "neural_eroded_preview.png")

    s = seedxel.Session()
    has_gpu = s.init_gpu()
    print(f"[1/4] Seedxel GPU initialized: {has_gpu}")

    # Step 1: Data Factory
    n_ds = s.add_node("ai.generate_dataset", "DataFactory")
    s.set_param(n_ds, "output_dir", ds_dir)
    s.set_param(n_ds, "sample_count", 6)
    s.set_param(n_ds, "resolution", 128)
    s.set_param(n_ds, "patches_per_sample", 256)
    s.set_output_node(n_ds)
    ds_rep = json.loads(s.cook_json())
    print(f"[2/4] Dataset generated: {ds_rep['dataset']['total_samples']} terrains, {ds_rep['dataset']['total_training_patches']} patches")

    # Step 2: Train Neural Surrogate
    trainer = os.path.join(os.path.dirname(__file__), "train_surrogate.py")
    out = subprocess.check_output(
        [sys.executable, trainer, "--dataset", ds_dir, "--out", model_path, "--task", "erosion_surrogate", "--epochs", "25"],
        text=True,
    )
    train_rep = json.loads(out.strip())
    print(f"[3/4] Trained surrogate: val MSE {train_rep['initial_val_mse']:.4f} -> {train_rep['final_val_mse']:.4f}")

    # Step 3: Run Native C++ `ai.neural_infer` on an unseen terrain!
    n_gen = s.add_node("terrain.generate_gpu", "UnseenTerrain")
    s.set_param(n_gen, "seed", 99999)
    s.set_param(n_gen, "width", 256)
    s.set_param(n_gen, "height", 256)
    n_inf = s.add_node("ai.neural_infer", "NeuralErosion")
    s.set_param(n_inf, "model_path", model_path)
    s.connect(n_gen, 0, n_inf, 0)
    s.set_output_node(n_inf)
    inf_rep = json.loads(s.cook_json())
    prev = json.loads(s.render_preview(preview_path))
    print(f"[4/4] Native C++ Neural Inference OK ({inf_rep['neural_infer']['infer_ms']:.2f} ms) -> {prev['path']}")


if __name__ == "__main__":
    main()
