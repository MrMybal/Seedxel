#include "sx/core/image_io.hpp"
#include "sx/io/exchange.hpp"
#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <cymcp/mcp.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage() {
    std::cout
        << "Seedxel CLI (Headless AI-First Procedural Engine)\n"
        << "Usage:\n"
        << "  seedxel-cli gpu-info\n"
        << "  seedxel-cli describe\n"
        << "  seedxel-cli demo [--out preview.png] [--viz 0..4] [--exr height.exr] [--glb mesh.glb] [--graph graph.sxg]\n"
        << "  seedxel-cli world-demo [--out world.png] [--roads-glb roads.glb] [--graph world.sxg]\n"
        << "  seedxel-cli city-demo [--out city.png] [--city-glb city.glb] [--ruins-glb ruins.glb] [--graph city.sxg]\n"
        << "  seedxel-cli export-ue5 --out-dir <pkg_dir> [--pcg-dir <pcg_dir>]\n"
        << "  seedxel-cli dataset --out-dir <dir> [--count 8] [--res 128]\n"
        << "  seedxel-cli infer <model.sxnn.json> [--out preview.png] [--seed 9999]\n"
        << "  seedxel-cli render-3d <unified|city|world|sdf|ruins|graph.sxg> --out render3d.png [--width 1024] [--height 768] [--mode 0..2] [--yaw 0.65] [--pitch 0.45] [--zoom 1] [--target-y 0] [--time day|sunset|night] [--rain 0..1] [--shadow-size 3072] [--export-glb scene.glb]\n"
        << "  seedxel-cli cook <graph.sxg> [--preview preview.png] [--viz 0..4] [--exr height.exr] [--glb mesh.glb]\n"
        << "  seedxel-cli invoke <operation> <args.json>\n"
        << "  seedxel-cli mcp                         (MCP server over stdio)\n";
}

} // namespace

int main(int argc, char** argv) {
    sx::mcp::Session session;
    std::string gpu_err;
    session.init_gpu({}, false, &gpu_err);

    auto& operations = session.operations();

    const std::string command = (argc > 1) ? argv[1] : "help";

    auto export_outputs = [&](const sx::graph::CookReport& report,
                              const std::string& out_png,
                              uint32_t viz_mode,
                              const std::string& out_exr,
                              const std::string& out_glb,
                              nlohmann::json& result) -> bool {
        std::string err;
        if (!out_png.empty()) {
            uint32_t w = 0, h = 0;
            std::vector<uint8_t> rgba;
            bool used_gpu = false;
            double gpu_ms = 0.0;
            if (!sx::graph::render_geometry_preview_rgba8(
                    report.output, session.eval_context(), w, h, rgba, &used_gpu, &gpu_ms, &err, viz_mode) ||
                !sx::write_png_rgba8(out_png, w, h, rgba.data(), &err)) {
                std::cerr << "Preview export failed: " << err << '\n';
                return false;
            }
            result["preview"] = {
                {"path", out_png}, {"width", w}, {"height", h}, {"viz_mode", viz_mode}, {"used_gpu", used_gpu}, {"gpu_ms", gpu_ms}};
        }
        if (!out_exr.empty() && report.output.heightfield) {
            auto hcol = sx::graph::resolve_heightfield_cpu(*report.output.heightfield, "height", session.eval_context(), nullptr, &err);
            if (!hcol || !sx::io::write_exr_f32(out_exr, report.output.heightfield->width, report.output.heightfield->height, hcol->data(), &err)) {
                std::cerr << "EXR export failed: " << err << '\n';
                return false;
            }
            result["exr"] = out_exr;
        }
        if (!out_glb.empty()) {
            std::shared_ptr<const sx::PolyMesh> mesh = report.output.mesh;
            if (!mesh && report.output.heightfield) {
                auto hcol = sx::graph::resolve_heightfield_cpu(*report.output.heightfield, "height", session.eval_context(), nullptr, &err);
                if (hcol) mesh = sx::io::heightfield_to_polymesh(*report.output.heightfield, *hcol, 2);
            }
            if (!mesh || !sx::io::write_mesh_glb(out_glb, *mesh, &err)) {
                std::cerr << "GLB export failed: " << err << '\n';
                return false;
            }
            result["glb"] = {{"path", out_glb}, {"vertices", mesh->vertex_count()}, {"triangles", mesh->triangle_count()}};
        }
        return true;
    };

    try {
        if (command == "help" || command == "--help" || command == "-h") {
            print_usage();
            return 0;
        }

        if (command == "gpu-info") {
            std::cout << operations.invoke("gpu.info", cymcp::Json::object()).dump(2) << '\n';
            return 0;
        }

        if (command == "describe") {
            std::cout << operations.describe().dump(2) << '\n';
            return 0;
        }

        if (command == "mcp") {
            session.create_demo_graph();
            cymcp::McpServer server(operations, "Seedxel");
            // One mutable graph and one GPU context per server.
            server.serve_stdio(std::cin, std::cout, 1);
            return 0;
        }

        if (command == "invoke") {
            if (argc < 4) {
                std::cerr << "Usage: seedxel-cli invoke <operation> <args.json>\n";
                return 2;
            }
            std::ifstream in(argv[3]);
            if (!in) {
                std::cerr << "Cannot open args file: " << argv[3] << '\n';
                return 1;
            }
            cymcp::Json args;
            in >> args;
            session.create_demo_graph();
            std::cout << operations.invoke(argv[2], args).dump(2) << '\n';
            return 0;
        }

        if (command == "demo") {
            std::string out_png, out_exr, out_glb, out_graph;
            uint32_t viz_mode = 0;
            for (int i = 2; i < argc; ++i) {
                const std::string_view arg(argv[i]);
                if (arg == "--out" && i + 1 < argc) out_png = argv[++i];
                else if (arg == "--exr" && i + 1 < argc) out_exr = argv[++i];
                else if (arg == "--glb" && i + 1 < argc) out_glb = argv[++i];
                else if (arg == "--graph" && i + 1 < argc) out_graph = argv[++i];
                else if (arg == "--viz" && i + 1 < argc) viz_mode = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            }

            session.create_demo_graph();
            const auto report = session.cook();
            nlohmann::json result = sx::mcp::cook_report_to_json(report);
            result["gpu"] = operations.invoke("gpu.info", cymcp::Json::object());
            if (!report.ok) {
                std::cerr << result.dump(2) << '\n';
                return 1;
            }
            if (!out_graph.empty()) {
                std::ofstream gout(out_graph);
                gout << session.graph().to_json().dump(2) << '\n';
                result["graph_file"] = out_graph;
            }
            if (!export_outputs(report, out_png, viz_mode, out_exr, out_glb, result)) {
                return 1;
            }
            std::cout << result.dump(2) << '\n';
            return 0;
        }

        if (command == "world-demo") {
            std::string out_png, out_roads_glb, out_graph;
            for (int i = 2; i < argc; ++i) {
                const std::string_view arg(argv[i]);
                if (arg == "--out" && i + 1 < argc) out_png = argv[++i];
                else if (arg == "--roads-glb" && i + 1 < argc) out_roads_glb = argv[++i];
                else if (arg == "--graph" && i + 1 < argc) out_graph = argv[++i];
            }
            session.create_world_demo_graph();
            const auto report = session.cook();
            nlohmann::json result = sx::mcp::cook_report_to_json(report);
            if (!report.ok) {
                std::cerr << result.dump(2) << '\n';
                return 1;
            }
            if (!out_graph.empty()) {
                std::ofstream gout(out_graph);
                gout << session.graph().to_json().dump(2) << '\n';
                result["graph_file"] = out_graph;
            }
            if (!out_roads_glb.empty()) {
                const auto n_rm = session.graph().add_node("roads.to_mesh", session.registry(), "RoadMesh");
                session.graph().connect(session.graph().output_node() - 1, 0, n_rm, 0); // connect graded roads
                // Reconnect directly from current output node which carries CurveNetwork!
                session.graph().connect(report.target_node, 0, n_rm, 0);
                const auto rm_rep = session.cook(n_rm);
                std::string err;
                if (rm_rep.ok && rm_rep.output.mesh && sx::io::write_mesh_glb(out_roads_glb, *rm_rep.output.mesh, &err)) {
                    result["roads_glb"] = {
                        {"path", out_roads_glb},
                        {"vertices", rm_rep.output.mesh->vertex_count()},
                        {"triangles", rm_rep.output.mesh->triangle_count()},
                    };
                }
            }
            if (!export_outputs(report, out_png, 0, {}, {}, result)) {
                return 1;
            }
            std::cout << result.dump(2) << '\n';
            return 0;
        }

        if (command == "city-demo") {
            std::string out_png, out_city_glb, out_ruins_glb, out_graph;
            for (int i = 2; i < argc; ++i) {
                const std::string_view arg(argv[i]);
                if (arg == "--out" && i + 1 < argc) out_png = argv[++i];
                else if (arg == "--city-glb" && i + 1 < argc) out_city_glb = argv[++i];
                else if (arg == "--ruins-glb" && i + 1 < argc) out_ruins_glb = argv[++i];
                else if (arg == "--graph" && i + 1 < argc) out_graph = argv[++i];
            }
            session.create_city_demo_graph();
            const auto report = session.cook();
            nlohmann::json result = sx::mcp::cook_report_to_json(report);
            if (!report.ok) {
                std::cerr << result.dump(2) << '\n';
                return 1;
            }
            if (!out_graph.empty()) {
                std::ofstream gout(out_graph);
                gout << session.graph().to_json().dump(2) << '\n';
                result["graph_file"] = out_graph;
            }
            if (!out_city_glb.empty()) {
                const auto n_cm = session.graph().add_node("city.to_mesh", session.registry(), "CityMesh");
                session.graph().connect(report.target_node, 0, n_cm, 0);
                const auto cm_rep = session.cook(n_cm);
                std::string err;
                if (cm_rep.ok && cm_rep.output.mesh && sx::io::write_mesh_glb(out_city_glb, *cm_rep.output.mesh, &err)) {
                    result["city_glb"] = {
                        {"path", out_city_glb},
                        {"vertices", cm_rep.output.mesh->vertex_count()},
                        {"triangles", cm_rep.output.mesh->triangle_count()},
                    };
                }
            }
            if (!out_ruins_glb.empty()) {
                const auto n_destr = session.graph().add_node("physics.fracture_and_destroy", session.registry(), "RuinedBuilding");
                session.graph().connect(report.target_node, 0, n_destr, 0);
                const auto d_rep = session.cook(n_destr);
                std::string err;
                if (d_rep.ok && d_rep.output.mesh && sx::io::write_mesh_glb(out_ruins_glb, *d_rep.output.mesh, &err)) {
                    result["ruins_glb"] = {
                        {"path", out_ruins_glb},
                        {"vertices", d_rep.output.mesh->vertex_count()},
                        {"triangles", d_rep.output.mesh->triangle_count()},
                        {"destruction", sx::mcp::cook_report_to_json(d_rep)["destruction"]},
                    };
                }
            }
            if (!export_outputs(report, out_png, 0, {}, {}, result)) {
                return 1;
            }
            std::cout << result.dump(2) << '\n';
            return 0;
        }

        if (command == "export-ue5") {
            std::string out_dir = "ue5_world_package";
            std::string pcg_dir;
            for (int i = 2; i < argc; ++i) {
                const std::string_view arg(argv[i]);
                if (arg == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
                else if (arg == "--pcg-dir" && i + 1 < argc) pcg_dir = argv[++i];
            }
            session.create_city_demo_graph();
            const auto city_out = session.graph().output_node();
            const auto n_seg = session.graph().add_node("game.segment_world", session.registry(), "SegmentL0L4");
            const auto n_exp = session.graph().add_node("game.export_ue5_package", session.registry(), "ExportUE5");
            session.graph().set_param(n_exp, "output_dir", out_dir);
            session.graph().connect(city_out, 0, n_seg, 0);
            session.graph().connect(n_seg, 0, n_exp, 0);

            auto final_node = n_exp;
            if (!pcg_dir.empty()) {
                const auto n_pcg = session.graph().add_node("unreal.export_pcg", session.registry(), "ExportPCG");
                session.graph().set_param(n_pcg, "output_dir", pcg_dir);
                session.graph().connect(n_exp, 0, n_pcg, 0);
                final_node = n_pcg;
            }
            session.graph().set_output_node(final_node);

            const auto report = session.cook();
            std::cout << sx::mcp::cook_report_to_json(report).dump(2) << '\n';
            return report.ok ? 0 : 1;
        }

        if (command == "dataset") {
            std::string out_dir = "seedxel_dataset";
            int64_t count = 8;
            int64_t res_n = 128;
            for (int i = 2; i < argc; ++i) {
                const std::string_view arg(argv[i]);
                if (arg == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
                else if (arg == "--count" && i + 1 < argc) count = std::strtoll(argv[++i], nullptr, 10);
                else if (arg == "--res" && i + 1 < argc) res_n = std::strtoll(argv[++i], nullptr, 10);
            }
            const auto n_ds = session.graph().add_node("ai.generate_dataset", session.registry(), "DataFactory");
            session.graph().set_param(n_ds, "output_dir", out_dir);
            session.graph().set_param(n_ds, "sample_count", count);
            session.graph().set_param(n_ds, "resolution", res_n);
            session.graph().set_output_node(n_ds);
            const auto report = session.cook();
            std::cout << sx::mcp::cook_report_to_json(report).dump(2) << '\n';
            return report.ok ? 0 : 1;
        }

        if (command == "infer") {
            if (argc < 3) {
                std::cerr << "Usage: seedxel-cli infer <model.sxnn.json> [--out preview.png] [--seed 9999]\n";
                return 2;
            }
            const std::string model_path = argv[2];
            std::string out_png;
            int64_t seed = 9999;
            for (int i = 3; i < argc; ++i) {
                const std::string_view arg(argv[i]);
                if (arg == "--out" && i + 1 < argc) out_png = argv[++i];
                else if (arg == "--seed" && i + 1 < argc) seed = std::strtoll(argv[++i], nullptr, 10);
            }
            const auto n_gen = session.graph().add_node("terrain.generate_gpu", session.registry(), "InputTerrain");
            session.graph().set_param(n_gen, "width", int64_t{256});
            session.graph().set_param(n_gen, "height", int64_t{256});
            session.graph().set_param(n_gen, "seed", seed);
            const auto n_inf = session.graph().add_node("ai.neural_infer", session.registry(), "NeuralSurrogate");
            session.graph().set_param(n_inf, "model_path", model_path);
            session.graph().connect(n_gen, 0, n_inf, 0);
            session.graph().set_output_node(n_inf);

            const auto report = session.cook();
            nlohmann::json result = sx::mcp::cook_report_to_json(report);
            if (!report.ok) {
                std::cerr << result.dump(2) << '\n';
                return 1;
            }
            if (!export_outputs(report, out_png, 0, {}, {}, result)) return 1;
            std::cout << result.dump(2) << '\n';
            return 0;
        }

        if (command == "render-3d") {
            if (argc < 3) {
                std::cerr << "Usage: seedxel-cli render-3d <unified|city|world|sdf|ruins|graph.sxg> --out render3d.png\n";
                return 2;
            }
            const std::string target = argv[2];
            std::string out_png = "seedxel_render3d.png";
            std::string out_glb;
            sx::viewport::Render3DOptions ropts;
            for (int i = 3; i < argc; ++i) {
                const std::string_view arg(argv[i]);
                if (arg == "--out" && i + 1 < argc) out_png = argv[++i];
                else if (arg == "--export-glb" && i + 1 < argc) out_glb = argv[++i];
                else if (arg == "--width" && i + 1 < argc) ropts.width = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
                else if (arg == "--height" && i + 1 < argc) ropts.height = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
                else if (arg == "--mode" && i + 1 < argc) ropts.mode = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
                else if (arg == "--yaw" && i + 1 < argc) ropts.camera.yaw_rad = std::strtof(argv[++i], nullptr);
                else if (arg == "--pitch" && i + 1 < argc) ropts.camera.pitch_rad = std::strtof(argv[++i], nullptr);
                else if (arg == "--zoom" && i + 1 < argc) ropts.distance_scale = std::strtof(argv[++i], nullptr);
                else if (arg == "--target-y" && i + 1 < argc) ropts.target_y_bias = std::strtof(argv[++i], nullptr);
                else if (arg == "--shadow-size" && i + 1 < argc) ropts.shadow_map_size = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
                else if (arg == "--rain" && i + 1 < argc) ropts.rain_wetness = std::strtof(argv[++i], nullptr);
                else if (arg == "--time" && i + 1 < argc) {
                    const std::string_view tv(argv[++i]);
                    if (tv == "sunset" || tv == "golden" || tv == "1") ropts.time_of_day = 1;
                    else if (tv == "night" || tv == "2") ropts.time_of_day = 2;
                    else ropts.time_of_day = 0;
                }
            }

            if (target == "city") {
                session.create_city_demo_graph();
            } else if (target == "unified") {
                session.create_unified_world_demo_graph();
            } else if (target == "world") {
                session.create_world_demo_graph();
            } else if (target == "sdf") {
                session.create_sdf_demo_graph();
            } else if (target == "ruins") {
                const auto n_d = session.graph().add_node("physics.fracture_and_destroy", session.registry(), "Ruins");
                session.graph().set_param(n_d, "building_index", int64_t{-1});
                session.graph().set_param(n_d, "blast_force", 220000.0);
                session.graph().set_output_node(n_d);
            } else {
                std::ifstream in(target);
                if (!in) { std::cerr << "Cannot open graph: " << target << '\n'; return 1; }
                nlohmann::json j;
                in >> j;
                sx::graph::Graph loaded;
                std::string err;
                if (!sx::graph::Graph::from_json(j, session.registry(), loaded, &err)) {
                    std::cerr << "Graph load failed: " << err << '\n';
                    return 1;
                }
                session.graph() = std::move(loaded);
            }

            const auto report = session.cook();
            if (!report.ok) {
                std::cerr << sx::mcp::cook_report_to_json(report).dump(2) << '\n';
                return 1;
            }

            std::vector<uint8_t> rgba;
            const auto st = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(
                report.output, session.eval_context(), ropts, rgba);
            std::string err;
            if (!st.ok || !sx::write_png_rgba8(out_png, st.width, st.height, rgba.data(), &err)) {
                std::cerr << "3D Render failed: " << (st.ok ? err : st.error) << '\n';
                return 1;
            }
            nlohmann::json out_j = {
                {"ok", true},
                {"scene", target},
                {"path", out_png},
                {"width", st.width},
                {"height", st.height},
                {"vertices", st.vertices},
                {"triangles", st.triangles},
                {"instances_submitted", st.instances_submitted},
                {"instances_visible", st.instances_visible},
                {"used_shadows", st.used_shadows},
                {"used_indirect_instancing", st.used_indirect_instancing},
                {"gpu_ms", st.gpu_ms},
                {"mode", ropts.mode},
                {"time_of_day", ropts.time_of_day},
                {"rain_wetness", ropts.rain_wetness},
            };
            if (!out_glb.empty()) {
                std::size_t gv = 0, gt = 0;
                std::string gerr;
                if (!sx::viewport::Vulkan3DRenderer::export_scene_glb(
                        report.output, session.eval_context(), out_glb, 2u, &gv, &gt, &gerr)) {
                    std::cerr << "AAA GLB export failed: " << gerr << '\n';
                    return 1;
                }
                out_j["exported_glb"] = {{"path", out_glb}, {"vertices", gv}, {"triangles", gt}};
            }
            std::cout << out_j.dump(2) << '\n';
            return 0;
        }

        if (command == "cook") {
            if (argc < 3) {
                std::cerr << "Usage: seedxel-cli cook <graph.sxg> [--preview out.png] [--viz 0..4] [--exr out.exr] [--glb out.glb]\n";
                return 2;
            }
            const std::string graph_path = argv[2];
            std::string out_png, out_exr, out_glb;
            uint32_t viz_mode = 0;
            for (int i = 3; i < argc; ++i) {
                const std::string_view arg(argv[i]);
                if (arg == "--preview" && i + 1 < argc) out_png = argv[++i];
                else if (arg == "--exr" && i + 1 < argc) out_exr = argv[++i];
                else if (arg == "--glb" && i + 1 < argc) out_glb = argv[++i];
                else if (arg == "--viz" && i + 1 < argc) viz_mode = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            }

            std::ifstream in(graph_path);
            if (!in) {
                std::cerr << "Cannot open graph file: " << graph_path << '\n';
                return 1;
            }
            nlohmann::json j;
            in >> j;

            sx::graph::Graph loaded;
            std::string err;
            if (!sx::graph::Graph::from_json(j, session.registry(), loaded, &err)) {
                std::cerr << "Failed to load graph: " << err << '\n';
                return 1;
            }
            session.graph() = std::move(loaded);
            const auto report = session.cook();
            nlohmann::json result = sx::mcp::cook_report_to_json(report);
            if (!report.ok) {
                std::cerr << result.dump(2) << '\n';
                return 1;
            }
            if (!export_outputs(report, out_png, viz_mode, out_exr, out_glb, result)) {
                return 1;
            }
            std::cout << result.dump(2) << '\n';
            return 0;
        }

        std::cerr << "Unknown command: " << command << '\n';
        print_usage();
        return 2;
    } catch (const std::exception& e) {
        std::cerr << nlohmann::json{{"error", e.what()}}.dump(2) << '\n';
        return 1;
    }
}
