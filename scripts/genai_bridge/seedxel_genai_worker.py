#!/usr/bin/env python3
"""
Seedxel External Generative AI Worker (scripts/genai_bridge/seedxel_genai_worker.py)
-----------------------------------------------------------------------------------
Pluggable inference bridge invoked by Seedxel's `ai.generative_bridge` DAG operator.

Supported backends
  1. onnx_external runs single-channel NCHW heightfield super-resolution with ONNX Runtime and OpenEXR.
  2. http_local calls a compatible /sdapi/v1/txt2img or /generate_glb endpoint.
  3. python_worker uses Diffusers or synthesizes a modular GLB locally.
"""

import argparse
import base64
import json
import math
import os
import struct
import urllib.request
from pathlib import Path


def write_minimal_glb_facade_bay(out_path: str, prompt: str) -> None:
    """Writes a valid binary glTF 2.0 (.glb) procedural architectural bay fallback."""
    # Simple beveled facade bay (2 boxes: wall + cornice)
    verts = []
    norms = []
    indices = []

    def add_box(cx, cy, cz, w, h, d):
        hx, hy, hz = w * 0.5, h * 0.5, d * 0.5
        faces = [
            ([(cx-hx,cy-hy,cz+hz),(cx+hx,cy-hy,cz+hz),(cx+hx,cy+hy,cz+hz),(cx-hx,cy+hy,cz+hz)], (0,0,1)),
            ([(cx+hx,cy-hy,cz-hz),(cx-hx,cy-hy,cz-hz),(cx-hx,cy+hy,cz-hz),(cx+hx,cy+hy,cz-hz)], (0,0,-1)),
            ([(cx+hx,cy-hy,cz+hz),(cx+hx,cy-hy,cz-hz),(cx+hx,cy+hy,cz-hz),(cx+hx,cy+hy,cz+hz)], (1,0,0)),
            ([(cx-hx,cy-hy,cz-hz),(cx-hx,cy-hy,cz+hz),(cx-hx,cy+hy,cz+hz),(cx-hx,cy+hy,cz-hz)], (-1,0,0)),
            ([(cx-hx,cy+hy,cz+hz),(cx+hx,cy+hy,cz+hz),(cx+hx,cy+hy,cz-hz),(cx-hx,cy+hy,cz-hz)], (0,1,0)),
            ([(cx-hx,cy-hy,cz-hz),(cx+hx,cy-hy,cz-hz),(cx+hx,cy-hy,cz+hz),(cx-hx,cy-hy,cz+hz)], (0,-1,0)),
        ]
        for corners, n in faces:
            base = len(verts)
            for c in corners:
                verts.append(c)
                norms.append(n)
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    add_box(0.0, 1.6, 0.0, 4.0, 3.2, 0.42)
    add_box(0.0, 3.1, 0.16, 4.18, 0.28, 0.34)
    if "balcony" in prompt.lower() or "haussmann" in prompt.lower():
        add_box(0.0, 0.45, 0.55, 2.4, 0.14, 0.75)
        add_box(0.0, 0.92, 0.90, 2.4, 0.85, 0.08)

    min_p = [min(v[i] for v in verts) for i in range(3)]
    max_p = [max(v[i] for v in verts) for i in range(3)]

    pos_bin = b"".join(struct.pack("<fff", *v) for v in verts)
    nrm_bin = b"".join(struct.pack("<fff", *n) for n in norms)
    idx_bin = b"".join(struct.pack("<I", i) for i in indices)

    def pad4(b: bytes, fill: bytes = b"\x00") -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + fill * (4 - rem)

    bin_chunk = pad4(pos_bin + nrm_bin + idx_bin)
    gltf = {
        "asset": {"version": "2.0", "generator": "SeedxelGenAIWorker"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "GenAI_Asset"}],
        "meshes": [{
            "name": "GenAI_Asset",
            "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}],
        }],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bin), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bin), "byteLength": len(nrm_bin), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bin) + len(nrm_bin), "byteLength": len(idx_bin), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3", "min": min_p, "max": max_p},
            {"bufferView": 1, "componentType": 5126, "count": len(norms), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": len(indices), "type": "SCALAR"},
        ],
    }
    json_chunk = pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<I4s", len(json_chunk), b"JSON"))
        f.write(json_chunk)
        f.write(struct.pack("<I4s", len(bin_chunk), b"BIN\x00"))
        f.write(bin_chunk)


def try_http_local(req: dict) -> tuple[bool, str]:
    endpoint = req.get("endpoint_url", "").rstrip("/")
    task = req.get("task", "")
    if not endpoint:
        return False, "No endpoint_url configured"
    try:
        if task == "texture_pbr_gen":
            # Automatic1111 compatible endpoint (/sdapi/v1/txt2img)
            payload = json.dumps({
                "prompt": req.get("prompt", ""),
                "steps": 16,
                "width": 512,
                "height": 512,
                "seed": int(req.get("seed", 2026)),
            }).encode("utf-8")
            http_req = urllib.request.Request(
                f"{endpoint}/sdapi/v1/txt2img",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(http_req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("images"):
                    raw_png = base64.b64decode(data["images"][0])
                    Path(req["output_texture_png"]).write_bytes(raw_png)
                    return True, f"Generated texture via HTTP endpoint {endpoint}"
        elif task == "mesh_asset_gen":
            # TripoSR / InstantMesh local FastAPI convention (/generate_glb)
            payload = json.dumps({
                "prompt": req.get("prompt", ""),
                "seed": int(req.get("seed", 2026)),
            }).encode("utf-8")
            http_req = urllib.request.Request(
                f"{endpoint}/generate_glb",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(http_req, timeout=15.0) as resp:
                Path(req["output_mesh_glb"]).write_bytes(resp.read())
                return True, f"Generated 3D GLB mesh via HTTP endpoint {endpoint}"
    except Exception as exc:
        return False, f"HTTP local endpoint unreachable ({exc}); used fallback"
    return False, "Unsupported HTTP task"


def try_onnx_runtime(req: dict) -> tuple[bool, str]:
    model_path = req.get("model_path", "")
    if not model_path or not os.path.exists(model_path):
        return False, "No .onnx model_path supplied or file missing; used fallback"
    if req.get("task") != "heightfield_superres" or not req.get("input_height_exr"):
        return False, "ONNX super-resolution needs a connected heightfield"
    try:
        import numpy as np
        import onnxruntime as ort
        import OpenEXR

        with OpenEXR.File(req["input_height_exr"], separate_channels=True) as src:
            height = np.asarray(src.channels()["Y"].pixels, dtype=np.float32)
        scale = int(req["scale_factor"])
        expected = (1, 1, height.shape[0] * scale, height.shape[1] * scale)
        providers = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        chosen = [p for p in providers if p in ort.get_available_providers()]
        sess = ort.InferenceSession(model_path, providers=chosen)
        inp = sess.get_inputs()[0]
        if len(sess.get_inputs()) != 1 or len(inp.shape) != 4 or inp.type != "tensor(float)":
            return False, "Expected a single float32 NCHW heightfield input"
        output = sess.run([sess.get_outputs()[0].name], {inp.name: height[None, None]})[0]
        if output.shape != expected or not np.isfinite(output).all():
            return False, f"Expected a finite heightfield of shape {expected}, received {output.shape}"
        pixels = np.ascontiguousarray(output[0, 0], dtype=np.float32)
        with OpenEXR.File({}, {"Y": pixels}) as dst:
            dst.write(req["output_height_exr"])
        return True, f"Upscaled heightfield with {Path(model_path).name} on {sess.get_providers()[0]}"
    except Exception as exc:
        return False, f"ONNX inference failed ({exc})"


def try_diffusers_local(req: dict) -> tuple[bool, str]:
    model_path = req.get("model_path", "")
    task = req.get("task", "")
    if not model_path or task != "texture_pbr_gen":
        return False, "No local diffusers checkpoint specified; used deterministic synthesis"
    try:
        import torch  # type: ignore
        from diffusers import AutoPipelineForText2Image  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        # A graph names the model: refuse pickled weights, which can run code when loaded.
        pipe = AutoPipelineForText2Image.from_pretrained(model_path, torch_dtype=dtype, use_safetensors=True).to(device)
        gen = torch.Generator(device=device).manual_seed(int(req.get("seed", 2026)))
        img = pipe(req.get("prompt", ""), num_inference_steps=16, width=512, height=512, generator=gen).images[0]
        img.save(req["output_texture_png"])
        return True, f"Synthesized PBR texture with Diffusers ({model_path}) on {device}"
    except Exception as exc:
        return False, f"PyTorch/Diffusers unavailable ({exc}); used deterministic synthesis"


def main() -> int:
    parser = argparse.ArgumentParser(description="Seedxel External GenAI Bridge Worker")
    parser.add_argument("--request", required=True, help="Path to request.json written by Seedxel")
    args = parser.parse_args()

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    backend = req.get("backend", "python_worker")
    task = req.get("task", "heightfield_superres")
    prompt = req.get("prompt", "")

    used_backend = "python_worker_fallback"
    notes = ""
    external_ok = False

    if backend == "http_local":
        external_ok, notes = try_http_local(req)
        if external_ok:
            used_backend = "http_local"
    elif backend == "onnx_external":
        external_ok, notes = try_onnx_runtime(req)
        if external_ok:
            used_backend = "onnx_external"
    elif backend == "python_worker":
        external_ok, notes = try_diffusers_local(req)
        if external_ok:
            used_backend = "diffusers_pytorch"

    # Always emit a valid asset artifact if external runtime wasn't present
    if not external_ok and task == "mesh_asset_gen":
        write_minimal_glb_facade_bay(req["output_mesh_glb"], prompt)
        used_backend = "python_worker_glb_synth"

    resp = {
        "ok": external_ok or used_backend == "python_worker_glb_synth",
        "task": task,
        "backend_used": used_backend,
        "notes": notes or f"Completed {task} via {used_backend}",
    }
    Path(req["response_json"]).write_text(json.dumps(resp, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
