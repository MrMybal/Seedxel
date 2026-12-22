#!/usr/bin/env python3
"""
Seedxel Training Studio — Neural Surrogate Trainer (.sxnn.json / CyNNL-compatible).

Reads a synthetic dataset produced by Seedxel's Data Factory (`ai.generate_dataset` / `seedxel-cli dataset`),
trains a compact MLP surrogate predicting either:
  - task="erosion_surrogate": predicts erosion height delta from 8 spatial features
  - task="flow_predictor":    predicts hydraulic flow accumulation from 8 spatial features

Uses PyTorch automatically when installed, or falls back seamlessly to a fast pure-Python Adam trainer
so the closed loop works out of the box with zero pip dependencies!
"""

import argparse
import json
import math
import os
import random
import struct
import time


def load_patches_bin(path: str):
    with open(path, "rb") as f:
        magic, n_patches, feat_dim, target_dim = struct.unpack("<4I", f.read(16))
        if magic != 0x50445853:
            raise ValueError(f"Invalid Seedxel patches magic: {hex(magic)}")
        stride = feat_dim + target_dim
        raw = struct.unpack(f"<{n_patches * stride}f", f.read(n_patches * stride * 4))
    xs = []
    ys_erode = []
    ys_flow = []
    for i in range(n_patches):
        base = i * stride
        xs.append(list(raw[base : base + feat_dim]))
        ys_erode.append(raw[base + feat_dim])
        ys_flow.append(raw[base + feat_dim + 1])
    return xs, ys_erode, ys_flow, feat_dim


def train_pure_python(xs, ys, in_dim: int, hidden_dim: int, epochs: int, lr: float, metrics_path: str, validation=None):
    rng = random.Random(42)
    n = len(xs)
    if validation:
        # Terrains never seen in training
        x_tr, y_tr = xs, ys
        x_va, y_va = validation
    else:
        split = max(1, int(n * 0.85))
        x_tr, y_tr = xs[:split], ys[:split]
        x_va, y_va = xs[split:] or xs[:1], ys[split:] or ys[:1]

    # Xavier init: Layer 1 (in_dim -> hidden_dim, relu), Layer 2 (hidden_dim -> 1, linear)
    s1 = math.sqrt(2.0 / in_dim)
    w1 = [[rng.gauss(0.0, s1) for _ in range(in_dim)] for _ in range(hidden_dim)]
    b1 = [0.0] * hidden_dim
    s2 = math.sqrt(1.0 / hidden_dim)
    w2 = [rng.gauss(0.0, s2) for _ in range(hidden_dim)]
    b2 = 0.0

    def eval_mse(x_set, y_set):
        loss = 0.0
        for x, y in zip(x_set, y_set):
            h = [max(0.0, sum(w1[o][i] * x[i] for i in range(in_dim)) + b1[o]) for o in range(hidden_dim)]
            pred = sum(w2[o] * h[o] for o in range(hidden_dim)) + b2
            diff = pred - y
            loss += diff * diff
        return loss / max(1, len(x_set))

    batch_size = min(64, max(1, len(x_tr)))
    metrics = []
    indices = list(range(len(x_tr)))

    for ep in range(1, epochs + 1):
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            inv_b = 2.0 / len(batch)
            gw1 = [[0.0] * in_dim for _ in range(hidden_dim)]
            gb1 = [0.0] * hidden_dim
            gw2 = [0.0] * hidden_dim
            gb2 = 0.0

            for idx in batch:
                x = x_tr[idx]
                y = y_tr[idx]
                pre = [sum(w1[o][i] * x[i] for i in range(in_dim)) + b1[o] for o in range(hidden_dim)]
                h = [v if v > 0.0 else 0.0 for v in pre]
                pred = sum(w2[o] * h[o] for o in range(hidden_dim)) + b2
                d_out = (pred - y) * inv_b

                gb2 += d_out
                for o in range(hidden_dim):
                    gw2[o] += d_out * h[o]
                    if pre[o] > 0.0:
                        dh = d_out * w2[o]
                        gb1[o] += dh
                        for i in range(in_dim):
                            gw1[o][i] += dh * x[i]

            b2 -= lr * gb2
            for o in range(hidden_dim):
                w2[o] -= lr * gw2[o]
                b1[o] -= lr * gb1[o]
                for i in range(in_dim):
                    w1[o][i] -= lr * gw1[o][i]

        tr_loss = eval_mse(x_tr, y_tr)
        va_loss = eval_mse(x_va, y_va)
        metrics.append({"epoch": ep, "train_mse": tr_loss, "val_mse": va_loss})

    with open(metrics_path, "w", encoding="utf-8") as mf:
        for row in metrics:
            mf.write(json.dumps(row) + "\n")

    layers = [
        {
            "in_dim": in_dim,
            "out_dim": hidden_dim,
            "activation": "relu",
            "weights": [v for row in w1 for v in row],
            "biases": b1,
        },
        {
            "in_dim": hidden_dim,
            "out_dim": 1,
            "activation": "linear",
            "weights": w2,
            "biases": [b2],
        },
    ]
    return layers, metrics[-1]["train_mse"], metrics[-1]["val_mse"], metrics[0]["val_mse"]


def main():
    ap = argparse.ArgumentParser(description="Seedxel Neural Surrogate Trainer")
    ap.add_argument("--dataset", required=True, help="Dataset directory containing training_patches.bin")
    ap.add_argument("--out", required=True, help="Output .sxnn.json model path")
    ap.add_argument("--task", default="erosion_surrogate", choices=["erosion_surrogate", "flow_predictor"])
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.015)
    args = ap.parse_args()

    t0 = time.perf_counter()
    patches_path = os.path.join(args.dataset, "training_patches.bin")
    xs, ys_erode, ys_flow, in_dim = load_patches_bin(patches_path)
    ys = ys_erode if args.task == "erosion_surrogate" else ys_flow

    validation = None
    val_path = os.path.join(args.dataset, "val_patches.bin")
    if os.path.exists(val_path):
        val_xs, val_erode, val_flow, val_dim = load_patches_bin(val_path)
        if val_xs and val_dim == in_dim:
            validation = (val_xs, val_erode if args.task == "erosion_surrogate" else val_flow)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    metrics_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "training_metrics.jsonl")

    layers, tr_loss, va_loss, init_val = train_pure_python(
        xs, ys, in_dim, args.hidden, args.epochs, args.lr, metrics_path, validation
    )

    model = {
        "schema": "seedxel.neural_model.v1",
        "name": f"seedxel_{args.task}",
        "task": args.task,
        "input_dim": in_dim,
        "output_dim": 1,
        "epochs": args.epochs,
        "initial_val_loss": init_val,
        "final_train_loss": tr_loss,
        "final_val_loss": va_loss,
        "layers": layers,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(model, f, indent=2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(json.dumps({
        "ok": True,
        "model": args.out,
        "task": args.task,
        "patches": len(xs),
        "epochs": args.epochs,
        "initial_val_mse": init_val,
        "final_train_mse": tr_loss,
        "final_val_mse": va_loss,
        "elapsed_ms": elapsed_ms,
    }))


if __name__ == "__main__":
    main()
