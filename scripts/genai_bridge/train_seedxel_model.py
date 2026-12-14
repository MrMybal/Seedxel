#!/usr/bin/env python3
"""
Seedxel External Neural Trainer (scripts/genai_bridge/train_seedxel_model.py)
-----------------------------------------------------------------------------
Consumes `training_patches.bin` exported by Seedxel's `ai.generate_dataset`
(Data Factory), trains an erosion/terrain surrogate MLP in PyTorch (GPU/CPU)
with a pure-Python linear regression fallback. Outputs include
  1. `<out>.sxnn.json` — read by ai.neural_infer.
  2. `<out>.onnx`      — standard ONNX graph (when torch + onnx are installed).
"""

import argparse
import json
import struct
from pathlib import Path


def read_training_patches(path: str):
    raw = Path(path).read_bytes()
    magic, num_patches, feat_dim, target_dim = struct.unpack_from("<IIII", raw, 0)
    if magic != 0x50445853:  # 'SXDP'
        raise ValueError(f"Invalid training_patches.bin magic: {hex(magic)}")
    if (feat_dim, target_dim) != (8, 2) or len(raw) != 16 + num_patches * 40:
        raise ValueError("Expected 8 features and 2 targets per Seedxel patch")
    offset = 16
    stride = (feat_dim + target_dim) * 4
    xs, ys = [], []
    for i in range(num_patches):
        vals = struct.unpack_from(f"<{feat_dim + target_dim}f", raw, offset + i * stride)
        xs.append(list(vals[:feat_dim]))
        ys.append(list(vals[feat_dim:]))
    return xs, ys, feat_dim, target_dim


def train_and_export(patches_bin: str, out_sxnn: str, out_onnx: str | None, epochs: int, hidden: int) -> None:
    xs, ys, in_dim, out_dim = read_training_patches(patches_bin)
    n = len(xs)
    if n < 4:
        raise ValueError("Need at least 4 patches to train")

    if epochs < 1 or hidden < 1:
        raise ValueError("epochs and hidden must be positive")
    used_torch = False
    layers_json = []
    final_loss = 0.0

    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X = torch.tensor(xs, dtype=torch.float32, device=device)
        Y = torch.tensor(ys, dtype=torch.float32, device=device)

        model = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        loss_fn = nn.MSELoss()

        for _ in range(epochs):
            opt.zero_grad()
            pred = model(X)
            loss = loss_fn(pred, Y)
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

        linears = [m for m in model if isinstance(m, nn.Linear)]
        for idx, lin in enumerate(linears):
            # Seedxel .sxnn.json expects row-major [out_dim * in_dim] weights matching CyNNL!
            w = lin.weight.detach().cpu().reshape(-1).tolist()
            b = lin.bias.detach().cpu().reshape(-1).tolist()
            layers_json.append({
                "in_dim": int(lin.in_features),
                "out_dim": int(lin.out_features),
                "activation": "linear" if idx + 1 == len(linears) else "relu",
                "weights": w,
                "biases": b,
            })

        used_torch = True
    except ImportError:
        # Fit both targets by full-batch gradient descent. The inverse mean
        # squared feature norm bounds the step size without NumPy.
        weights = [[0.0] * in_dim for _ in range(out_dim)]
        biases = [sum(y[k] for y in ys) / n for k in range(out_dim)]
        step = 1.0 / (n + sum(v * v for x in xs for v in x))
        for _ in range(epochs):
            for k, row in enumerate(weights):
                errors = [sum(w * v for w, v in zip(row, x)) + biases[k] - y[k]
                          for x, y in zip(xs, ys)]
                biases[k] -= step * sum(errors)
                for i in range(in_dim):
                    row[i] -= step * sum(error * x[i] for error, x in zip(errors, xs))
        layers_json = [{"in_dim": in_dim, "out_dim": out_dim, "activation": "linear",
                        "weights": [w for row in weights for w in row], "biases": biases}]
        final_loss = sum((sum(w * v for w, v in zip(row, x)) + biases[k] - y[k]) ** 2
                         for x, y in zip(xs, ys) for k, row in enumerate(weights)) / (n * out_dim)

    if out_onnx:
        if not used_torch:
            raise RuntimeError("ONNX export requires PyTorch and its ONNX dependencies")
        Path(out_onnx).parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.zeros((1, in_dim), dtype=torch.float32, device=device)
        torch.onnx.export(model, dummy, out_onnx, input_names=["features"], output_names=["delta_flow"])

    spec = {
        "schema": "seedxel.sxnn.v1",
        "name": Path(out_sxnn).stem,
        "task": "erosion_surrogate",
        "trainer": "pytorch" if used_torch else "python_fallback",
        "input_dim": in_dim,
        "output_dim": out_dim,
        "epochs": epochs,
        "final_train_loss": final_loss,
        "layers": layers_json,
    }
    Path(out_sxnn).parent.mkdir(parents=True, exist_ok=True)
    Path(out_sxnn).write_text(json.dumps(spec, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[OK] Trained ({spec['trainer']}) on {n} patches -> {out_sxnn} (loss={final_loss:.6f})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Seedxel Neural Surrogate from ai.generate_dataset output")
    ap.add_argument("--patches", required=True, help="Path to training_patches.bin")
    ap.add_argument("--out-sxnn", required=True, help="Output .sxnn.json path")
    ap.add_argument("--out-onnx", default=None, help="Optional output .onnx path")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--hidden", type=int, default=32)
    args = ap.parse_args()
    train_and_export(args.patches, args.out_sxnn, args.out_onnx, args.epochs, args.hidden)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
