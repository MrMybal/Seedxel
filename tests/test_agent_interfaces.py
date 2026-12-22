"""Exercise the same scenes through real JSON-RPC over stdio and the optional Python SDK."""

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

WORKERS = Path(__file__).resolve().parents[1] / "scripts" / "genai_bridge"


class McpClient:
    def __init__(self, process):
        self.process = process
        self.seq = 0
        self.request("initialize", {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "seedxel-tests", "version": "1"},
        })
        self.request("notifications/initialized", {}, notify=True)

    def request(self, method, params, notify=False):
        self.seq += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            msg["id"] = self.seq
        self.process.stdin.write(json.dumps(msg) + "\n")
        self.process.stdin.flush()
        if notify:
            return
        line = self.process.stdout.readline()
        assert line, f"MCP closed during {method}"
        reply = json.loads(line)
        assert reply["id"] == self.seq and "result" in reply, reply
        return reply["result"]

    def invoke(self, name, arguments):
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        assert not result.get("isError"), (name, result)
        return result["structuredContent"]


def create_test_model(path):
    """Build a local 2x nearest-neighbor test model. No network or pretrained weights."""
    import onnx
    from onnx import TensorProto, helper

    scales = helper.make_tensor("scales", TensorProto.FLOAT, [4], [1, 1, 2, 2])
    resize = helper.make_node("Resize", ["height", "", "scales"], ["upscaled"], mode="nearest")
    graph = helper.make_graph([resize], "scale", [
        helper.make_tensor_value_info("height", TensorProto.FLOAT, [1, 1, "h", "w"])], [
        helper.make_tensor_value_info("upscaled", TensorProto.FLOAT, [1, 1, "oh", "ow"])], [scales])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def check_local_http(generate, glb, png):
    """Serve real artifacts on loopback, without external services or network downloads."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/generate_glb":
                body = glb
            elif self.path == "/sdapi/v1/txt2img":
                body = json.dumps({"images": [base64.b64encode(png).decode()]}).encode()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for task, key, data in [("mesh_asset_gen", "genai_output_glb", glb),
                                    ("texture_pbr_gen", "genai_output_texture", png)]:
                info = generate(task, f"http://127.0.0.1:{server.server_port}")
                assert info["genai_backend"] == "http_local", info
                assert Path(info[key]).read_bytes() == data
        finally:
            server.shutdown()
            thread.join()


def exercise(invoke, work, bundled=False):
    def call(name, **args):
        result = invoke(name, args)
        assert result.get("ok", True), (name, result.get("error"))
        return result

    defs = {op["type"]: op for op in call("graph.list_operators")["operators"]}
    seen = set()

    def add(kind, source=None, **params):
        valid = {p["name"] for p in defs[kind]["params"]}
        assert valid.issuperset(params), (kind, params.keys() - valid)
        node = call("graph.add_node", type=kind, params=params)["id"]
        if source is not None:
            call("graph.connect", from_node=source, to_node=node)
        return node

    def cook(target=0):
        report = call("graph.cook", target_node=target)
        seen.update(p["node_type"] for p in report["profiles"])
        return report

    print(f"{len(defs)} operators. Testing unified scene, editing and simulations")
    assert not call("graph.command", command="help")["changed"]
    root = call("graph.reset", scene="unified")["output_node"]
    scene = call("graph.get")
    assert root == scene["output_node"]
    world = cook()
    assert world["city"]["districts"] and world["city"]["parcels"] and world["city"]["blocks"]
    assert world["curves"]["elevated"] and world["curves"]["rail"]
    assert "talus_mask" in world["heightfield"]["layers"]
    assert "waterfall_cells" in world["metadata"] and int(world["metadata"]["countryside_fields"])
    assert int(world["metadata"]["cga_styled_buildings"])
    brush = add("edit.paint_zone_mask", root, strokes_json=[
        {"x": 420, "z": 460, "radius": 45, "zone": "Park", "strength": 1.0}])
    assert cook(brush)["metadata"]["paint_strokes_applied"] == "1"
    road = add("edit.draw_road_spline", brush, road_class="Highway", elevated=True)
    call("graph.set_param", node_id=road, param="points_json",
         value=[{"x": 120, "z": 200}, {"x": 350, "z": 280}, {"x": 620, "z": 240}])
    call("graph.set_output", node_id=road)
    assert cook()["curves"]["edges"] == world["curves"]["edges"] + 1
    traffic = cook(add("sim.crowd_and_traffic", root, max_pedestrians=12, max_vehicles=6, sim_steps=10))
    assert float(traffic["metadata"]["crowd_total_distance_m"]) > 0
    fluid = cook(add("sim.fluid_3d_eulerian", grid_res=20, sim_steps=10))["metadata"]
    assert float(fluid["fluid3d_divergence_after"]) < float(fluid["fluid3d_divergence_before"])
    cloth = add("sim.neural_cloth", root)
    assert int(cook(cloth)["metadata"]["cloth_constraints_solved"]) > 0
    assert int(cook(add("sim.neural_softbody", cloth))["metadata"]["softbody_constraints"]) > 0
    assert float(cook(add("sim.neural_fluid", root))["metadata"]["fluid_max_speed_ms"]) > 0
    assert cook(add("city.to_mesh", root, pierce_openings=True))["mesh"]["triangles"] > 0

    junctions = add("roads.generate_intersections", root)
    assert cook(junctions)["curves"]["intersections"] > 0
    assert cook(add("foliage.forest", junctions, years=40))["instances"]["count"] > 0

    call("graph.set_output", node_id=root)
    city = call("city.summary")
    page = call("city.list_buildings", limit=5)
    assert page["total"] == city["buildings"] and len(page["items"]) == 5 and page["next_offset"] == 5
    building = call("city.get_building", index=page["items"][0]["index"], limit=3)
    assert building["rooms_page"]["total"] == page["items"][0]["rooms"]
    before = len(call("graph.get")["nodes"])
    extra = add("roads.to_mesh", root)
    call("graph.disconnect", to_node=extra)
    call("graph.remove_node", node_id=extra)
    assert call("graph.undo")["nodes"] == before + 1 and call("graph.redo")["nodes"] == before

    print("Testing Python bridge, modular kit, trees, PBR maps and animation files")
    worker = dict(python_exe=sys.executable)
    if not bundled:
        worker["worker_script"] = str(WORKERS / "seedxel_genai_worker.py")
    generated = cook(add("ai.generative_bridge", task="mesh_asset_gen", backend="python_worker", **worker))
    meta = generated["metadata"]
    assert meta["genai_backend"] == "python_worker_glb_synth", meta
    kit = work / "external kit"
    kit.mkdir()
    for name in ("haussmann_window", "haussmann_door_shop", "haussmann_roof_mansard"):
        shutil.copyfile(meta["genai_output_glb"], kit / (name + ".glb"))
    modules = cook(add("city.assemble_modular_kit", root, kit_path=str(kit), max_buildings=4))
    assert int(modules["metadata"]["modular_kit_modules_assembled"]) > 0
    tree = add("foliage.generate_tree_mesh", species="oak", lod=0)
    detail = cook(tree)["mesh"]["triangles"]
    call("graph.set_param", node_id=tree, param="lod", value=3)
    assert detail > cook(tree)["mesh"]["triangles"] > 0
    for extension in ("glb", "obj", "usda"):
        path = str(work / ("tree." + extension))
        cook(add("io.export_mesh", tree, path=path))
        assert cook(add("io.import_mesh", path=path))["mesh"]["triangles"] > 0
    maps = cook(add("mat.generate_pbr_textures", preset="masonry", resolution=64,
                    output_dir=str(work / "pbr")))["metadata"]
    for key in ("pbr_albedo_png", "pbr_normal_png"):
        assert Path(maps[key]).read_bytes().startswith(b"\x89PNG")
    fractured = cook(add("physics.material_fracture", material="wood", piece_count=24))
    assert fractured["destruction"]["pieces"] > 0
    animated = add("physics.fracture_and_destroy", building_index=-1, sim_frames=12)
    exported = cook(add("physics.export_destruction_anim", animated,
                        output_prefix=str(work / "scene")))["metadata"]
    pieces = call("destruction.list_pieces", target_node=animated, limit=2)
    assert pieces["total"] == call("destruction.summary", target_node=animated)["pieces"]
    track = call("destruction.get_frames", target_node=animated, pieces=[0], max_frames=5)["pieces"][0]["track"]
    assert len(track) == 5 and len(track[0]) == 6
    for key in ("exported_anim_usda", "exported_vat_pos", "exported_vat_rot",
                "exported_vat_meta", "exported_vat_rest_glb"):
        assert Path(exported[key]).stat().st_size > 0

    print("Testing dataset, external training and native inference")
    call("graph.reset", scene="empty")
    terrain = add("terrain.generate_gpu", width=64, height=64)
    call("graph.set_output", node_id=terrain)
    sr = cook(add("ai.generative_bridge", terrain, task="heightfield_superres", scale_factor=2))
    assert sr["heightfield"]["width"] == 2 * cook(terrain)["heightfield"]["width"]
    if all(find_spec(name) for name in ("onnx", "onnxruntime", "OpenEXR")):
        print("Testing ONNX heightfield inference")
        path = work / "test.onnx"
        create_test_model(path)
        up = cook(add("ai.generative_bridge", terrain, task="heightfield_superres",
                      backend="onnx_external", model_path=str(path), scale_factor=2, **worker))
        assert up["metadata"]["genai_backend"] == "onnx_external", up["metadata"]
        assert up["heightfield"]["width"] == sr["heightfield"]["width"]
        assert up["heightfield"]["max"] == cook(terrain)["heightfield"]["max"]
    tex = cook(add("ai.generative_bridge", task="texture_pbr_gen", backend="python_worker", **worker))
    assert tex["metadata"]["genai_backend"] == "procedural_fallback"
    assert Path(tex["metadata"]["genai_output_texture"]).read_bytes().startswith(b"\x89PNG")

    def generate(task, url):
        return cook(add("ai.generative_bridge", task=task, backend="http_local",
                        endpoint_url=url, **worker))["metadata"]

    check_local_http(generate, Path(meta["genai_output_glb"]).read_bytes(),
                     Path(tex["metadata"]["genai_output_texture"]).read_bytes())
    dataset = add("ai.generate_dataset", output_dir=str(work / "data"), resolution=64,
                  sample_count=1, patches_per_sample=32, export_previews=False)
    model = str(work / "tiny model.sxnn.json")
    trainer = add("ai.train_external", dataset, python_exe=sys.executable, epochs=2, hidden=8,
                  trainer_script="" if bundled else str(WORKERS / "train_seedxel_model.py"), model_out=model)
    assert cook(trainer)["metadata"]["trained_model"] == model
    assert cook(add("ai.neural_infer", terrain, model_path=model))["neural_infer"]["output_layer"] == "height"

    paved = add("edit.draw_road_spline", terrain, road_class="Highway",
                points_json=[{"x": 120, "z": 200}, {"x": 350, "z": 280}, {"x": 620, "z": 240}])
    package_dir = work / "UE5 package"
    package = add("game.export_ue5_package", paved, output_dir=str(package_dir), export_baked_glbs=False)
    call("graph.set_output", node_id=package)
    manifest = package_dir / "seedxel_world.sxworld.json"
    assert Path(cook()["metadata"]["ue5_package_manifest"]) == manifest and manifest.is_file()
    print("Testing local Live Link, GLB and 3D rendering")
    port = call("live_link.control", action="start", port=0)["port"]
    with socket.create_connection(("127.0.0.1", port), timeout=10) as conn, conn.makefile("rb") as stream:
        deadline = time.monotonic() + 5
        while call("live_link.control", action="poll")["clients"] == 0:
            if time.monotonic() > deadline:
                raise TimeoutError("Live Link did not accept the loopback client")
            time.sleep(0.01)
        assert json.loads(stream.readline())["event"] == "hello"
        glb = work / "terrain.glb"
        export = call("io.export_scene_glb", path=str(glb), terrain_stride=2, publish=True)
        assert export["delivered"] == 1 and glb.read_bytes()[:4] == b"glTF"
        info = call("io.inspect_scene_glb", path=str(glb))
        assert info["material_slots"] and info["embedded_images"] == info["textures"] > 0, info
        update = json.loads(stream.readline())
        assert update["event"] == "scene_update" and Path(update["glb_path"]) == glb
        assert Path(update["world_package_path"]) == manifest
        assert update["triangles"] == export["triangles"] > 0
    assert not call("live_link.control", action="stop")["running"]
    if call("gpu.info")["available"]:
        png = work / "night.png"
        render = call("graph.render_3d_view", path=str(png), width=192, height=128, backend="native",
                      time_of_day=2, rain_wetness=0.5, enable_shadows=False, terrain_stride=2,
                      auto_frame=False, target_x=500, target_y=10, target_z=500, distance=800, fov_deg=50)
        assert render["used_camera"]["fov_deg"] == 50 and render["rain_wetness"] == 0.5
        assert render["triangles"] and png.read_bytes().startswith(b"\x89PNG")
        if os.environ.get("SEEDXEL_TEST_CYVEYL") == "1" and call("gpu.info")["cyveyl_available"]:
            for mode in ("raster_pure", "raster_forward", "hybrid", "pathtrace_realtime", "pathtrace_offline"):
                view = call("graph.render_3d_view", path=str(png), width=256, height=192,
                            backend="cyveyl", cyveyl_mode=mode, pathtrace_spp=2, enable_ddgi=True,
                            volumetric_clouds=True, volumetric_fog=True, time_of_day=1)
                print("Cyveyl", mode, "->", view["cyveyl_mode"], "RT", view["used_ray_tracing"])
                assert view["used_cyveyl"] and view["triangles"] > 0
    else:
        print("No Vulkan device. Skipping GPU screenshot.")
    expected = {
        "terrain.geology_strata", "terrain.bedrock_erosion_and_waterfalls",
        "roads.generate_highway_and_tunnels", "roads.generate_rail_and_quays",
        "city.apply_cga_grammar", "world.generate_countryside", "city.assemble_modular_kit",
        "edit.paint_zone_mask", "edit.draw_road_spline", "mat.generate_pbr_textures",
        "foliage.generate_tree_mesh", "physics.material_fracture", "physics.export_destruction_anim",
        "roads.generate_intersections", "foliage.forest",
        "sim.fluid_3d_eulerian", "sim.crowd_and_traffic", "ai.generative_bridge", "ai.train_external",
    }
    assert expected <= seen, expected - seen
    print("Evaluated", len(seen), "operator types:", ", ".join(sorted(seen)))
    return defs


def main():
    cli = Path(sys.argv[1]).resolve()
    bundled = (cli.parent.parent / "_cyinstall" / "app-install.json").is_file()
    with tempfile.TemporaryDirectory(prefix="seedxel mcp ") as folder:
        with subprocess.Popen([cli, "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, encoding="utf-8") as process:
            try:
                client = McpClient(process)
                tools = client.request("tools/list", {})["tools"]
                print("MCP stdio:", len(tools), "tools")
                operators = exercise(client.invoke, Path(folder), bundled)
            finally:
                process.stdin.close()
                if process.wait(timeout=20):
                    raise RuntimeError(f"MCP exited with code {process.returncode}")
    if len(sys.argv) > 2:
        sys.path.insert(0, sys.argv[2])
        import seedxel

        session = seedxel.Session()
        session.init_gpu()
        print("Python SDK:", len(session.describe()), "operations")
        schemas = lambda items: {t["name"]: t["inputSchema"] for t in items}
        assert schemas(tools) == schemas(session.describe())
        session.create_unified_world_demo_graph()
        assert session.invoke("graph.get")["output_node"]
        with tempfile.TemporaryDirectory(prefix="seedxel sdk ") as folder:
            sdk_operators = exercise(session.invoke, Path(folder), bundled)
            assert sdk_operators == operators
            if session.invoke("gpu.info")["available"]:
                info = json.loads(session.render_3d_view(str(Path(folder) / "sdk.png"), 192, 128,
                                  backend="native", time_of_day=1, enable_shadows=False))
                assert info["ok"] and info["time_of_day"] == 1
        print("Closing Python session")
        del session
        print("Python session closed")


if __name__ == "__main__":
    main()
