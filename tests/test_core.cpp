#include "test_support.hpp"

#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/file.hpp"
#include "sx/core/process.hpp"
#include "sx/gpu/slang_compiler.hpp"
#include "sx/graph/digital_asset.hpp"
#include "sx/graph/tiled_world.hpp"
#include "sx/mcp/session.hpp"

#include <atomic>
#include <cmath>
#include <numeric>

using namespace sx;
using sx::test::require;

namespace {

void rejected_connection_keeps_links() {
    mcp::Session s;
    auto& g = s.graph();
    const auto a = g.add_node("terrain.generate_gpu", s.registry());
    const auto b = g.add_node("terrain.remap", s.registry());
    const auto c = g.add_node("terrain.remap", s.registry());
    require(g.connect(a, 0, b, 0) && g.connect(b, 0, c, 0), "valid links refused");
    std::string err;
    require(!g.connect(c, 0, b, 0, &err) && !err.empty(), "a cycle was accepted");
    require(g.links().size() == 2, "a rejected cycle removed an existing link");
    require(!g.connect(a, 0, b, 9), "a link to a port that does not exist was accepted");
    require(!g.connect(a, 7, b, 0), "a link from a port that does not exist was accepted");
    require(g.links().size() == 2, "a rejected port removed an existing link");
}

void invalid_edits_and_json_are_refused() {
    mcp::Session s;
    auto& g = s.graph();
    const auto a = g.add_node("mesh.primitive", s.registry());
    require(!g.set_param(a, "no_such_parameter", int64_t{1}), "unknown parameter accepted");
    require(!g.set_output_node(99) && g.output_node() == a, "missing output node accepted");
    auto broken = [&](const char* text) {
        graph::Graph out;
        std::string err;
        return !graph::Graph::from_json(nlohmann::json::parse(text), s.registry(), out, &err) && !err.empty();
    };
    require(broken(R"({"nodes":[{"id":"x","type":"mesh.primitive"}]})"), "text id accepted");
    require(broken(R"({"nodes":[{"id":1,"type":"mesh.primitive"},{"id":1,"type":"mesh.primitive"}]})"), "duplicate id accepted");
    require(broken(R"({"nodes":[{"id":1,"type":"mesh.primitive"}],"output_node":99})"), "stale output accepted");
    require(broken(R"({"nodes":[{"id":1,"type":"mesh.primitive"}],"links":[{"to_node":1}]})"), "incomplete link accepted");
}

void undo_reuses_cooked_results() {
    mcp::Session s;
    auto& g = s.graph();
    const auto a = g.add_node("mesh.primitive", s.registry());
    const auto b = g.add_node("mesh.transform", s.registry());
    g.connect(a, 0, b, 0);
    graph::GraphHistory history;
    history.reset(g);
    require(s.cook(b).ok, "first cook failed");
    g.set_param(b, "tx", 5.0);
    history.push(g);
    require(s.cook(b).ok, "second cook failed");
    require(history.undo(g, s.registry()), "undo failed");
    const auto report = s.cook(b);
    require(report.ok, "cook after undo failed");
    for (const auto& p : report.profiles) require(p.cache_hit, "undo recooked " + p.node_type);
}

void parallel_for_covers_every_item_once() {
    std::vector<int> hits(100003, 0);
    parallel_for(0, hits.size(), 97, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) ++hits[i];
    });
    require(std::accumulate(hits.begin(), hits.end(), 0) == static_cast<int>(hits.size()), "items lost or repeated");
    std::atomic<int> nested{0};
    parallel_for(0, 64, 1, [&](std::size_t, std::size_t) {
        parallel_for(0, 10, 1, [&](std::size_t, std::size_t) { ++nested; });
    });
    require(nested == 640, "nested loops are wrong");
    bool caught = false;
    try {
        parallel_for(0, 1000, 1, [](std::size_t b, std::size_t) {
            if (b == 500) throw std::runtime_error("boom");
        });
    } catch (const std::runtime_error&) {
        caught = true;
    }
    require(caught, "an exception was lost");
}

void deleted_export_is_written_again() {
    const TemporaryDirectory dir("seedxel_core_test");
    const auto file = dir.path() / "mesh.glb";
    mcp::Session s;
    auto& g = s.graph();
    const auto a = g.add_node("mesh.primitive", s.registry());
    const auto b = g.add_node("io.export_mesh_glb", s.registry());
    g.set_param(b, "path", path_to_utf8(file));
    g.connect(a, 0, b, 0);
    require(s.cook(b).ok && std::filesystem::exists(file), "export failed");
    require(s.cook(b).profiles.back().cache_hit, "an untouched export was repeated");
    std::filesystem::remove(file);
    require(s.cook(b).ok && std::filesystem::exists(file), "a deleted export was not written again");
}

// An operator without input whose result carries `value()` in its metadata.
graph::OperatorDef source_of(const std::string& type, std::function<std::string()> value, bool cacheable) {
    graph::OperatorDef def;
    def.type = type;
    def.execute = [value, cacheable](const graph::NodeInstance&, const std::vector<GeometryContainer>&, const graph::EvalContext&) {
        graph::OpResult r;
        r.ok = true;
        r.cacheable = cacheable;
        r.output.metadata["value"] = value();
        return r;
    };
    return def;
}

void nothing_computed_from_an_uncacheable_result_is_reused() {
    mcp::Session s;
    int runs = 0;
    s.registry_mut().register_op(source_of("test.unstable", [&runs] { return std::to_string(++runs); }, false));
    graph::OperatorDef copy;
    copy.type = "test.copy";
    copy.input_count = 1;
    copy.execute = [](const graph::NodeInstance&, const std::vector<GeometryContainer>& in, const graph::EvalContext&) {
        graph::OpResult r;
        r.ok = true;
        r.output = in[0];
        return r;
    };
    s.registry_mut().register_op(copy);
    auto& g = s.graph();
    const auto a = g.add_node("test.unstable", s.registry());
    const auto b = g.add_node("test.copy", s.registry());
    const auto c = g.add_node("test.copy", s.registry());
    require(g.connect(a, 0, b, 0) && g.connect(b, 0, c, 0), "links refused");
    for (const char* expected : {"1", "2", "3"}) {
        const auto rep = s.cook(c);
        require(rep.ok && !rep.cacheable, "the report hides that its result must not be reused");
        require(rep.output.metadata.at("value") == expected, "a node kept a result computed from an uncacheable one: " + rep.output.metadata.at("value"));
    }
    const auto steady = g.add_node("mesh.primitive", s.registry());
    require(s.cook(steady).cacheable && s.cook(steady).profiles.back().cache_hit, "an ordinary node is not reused any more");
}

void assets_follow_their_files_and_report_their_faults() {
    const TemporaryDirectory dir("seedxel_core_test");
    mcp::Session s;
    std::string state = "one";
    auto def = source_of("test.file", [&state] { return state; }, true);
    def.dynamic_hash = [&state](const graph::NodeInstance&) { return state; };
    s.registry_mut().register_op(def);
    const auto file = dir.path() / "inside.glb";

    graph::DigitalAsset reader;
    reader.name = "reader";
    reader.internal_graph.add_node("test.file", s.registry());
    graph::DigitalAsset writer;
    writer.name = "writer";
    const auto box = writer.internal_graph.add_node("mesh.primitive", s.registry());
    const auto out = writer.internal_graph.add_node("io.export_mesh_glb", s.registry());
    writer.internal_graph.connect(box, 0, out, 0);
    writer.internal_graph.set_param(out, "path", path_to_utf8(file));
    writer.internal_graph.set_output_node(out);

    auto& g = s.graph();
    const auto r = g.add_node(graph::register_digital_asset(s.registry_mut(), reader), s.registry());
    require(s.cook(r).output.metadata.at("value") == "one", "the asset did not run");
    require(s.cook(r).profiles.back().cache_hit, "an unchanged asset ran again");
    state = "two";
    require(s.cook(r).output.metadata.at("value") == "two", "a change of a file read inside an asset was missed");

    const auto w = g.add_node(graph::register_digital_asset(s.registry_mut(), writer), s.registry());
    require(s.cook(w).ok && std::filesystem::exists(file), "the asset exported nothing");
    std::filesystem::remove(file);
    require(s.cook(w).ok && std::filesystem::exists(file), "a deleted export of an asset was not written again");

    graph::DigitalAsset loop;
    loop.name = "loop";
    loop.internal_graph.add_node("mesh.primitive", s.registry());
    const auto type = graph::register_digital_asset(s.registry_mut(), loop);
    loop.internal_graph = {};
    loop.internal_graph.add_node(type, s.registry());
    graph::register_digital_asset(s.registry_mut(), loop);
    const auto endless = s.cook(g.add_node(type, s.registry()));
    require(!endless.ok && endless.error.find("contains itself") != std::string::npos, "expected a recursion error, got: " + endless.error);

    graph::DigitalAsset stale = reader;
    stale.name = "stale";
    stale.exposed_params.push_back({"size", "Size", "", 99, "size_x", 1.0});
    const auto lost = s.cook(g.add_node(graph::register_digital_asset(s.registry_mut(), stale), s.registry()));
    require(!lost.ok && lost.error.find("'size'") != std::string::npos, "a parameter without target was ignored: " + lost.error);

    for (const char* text : {"", "[]", "{}", R"({"name":3})", R"({"name":"x","graph":{},"exposed_params":[{"asset_param":1}]})"}) {
        const auto broken = path_to_utf8(dir.path() / "broken.sxa");
        std::string error;
        require(write_file(broken, text, &error), error);
        graph::DigitalAsset loaded;
        require(!graph::load_digital_asset(broken, s.registry(), loaded, &error) && !error.empty(), std::string("accepted: ") + text);
    }
}

void drawn_road_is_one_corridor() {
    mcp::Session s;
    auto& g = s.graph();
    const auto a = g.add_node("terrain.generate_gpu", s.registry());
    const auto b = g.add_node("override.spline_edit", s.registry());
    g.set_param(a, "width", int64_t{256});
    g.set_param(a, "height", int64_t{256});
    g.connect(a, 0, b, 0);
    const auto rep = s.cook(b);
    require(rep.ok, rep.error);
    const auto mask = rep.output.heightfield->layer("road_mask");
    require(mask && mask->size() == 256u * 256u, "no road_mask");
    std::vector<uint8_t> seen(mask->size(), 0u);
    int parts = 0;
    for (std::size_t i = 0; i < mask->size(); ++i) {
        if (seen[i] || (*mask)[i] <= 0.5f) continue;
        ++parts;
        std::vector<std::size_t> todo{i};
        seen[i] = 1u;
        while (!todo.empty()) {
            const std::size_t k = todo.back(), x = k % 256u, y = k / 256u;
            todo.pop_back();
            const auto visit = [&](bool inside, std::size_t n) {
                if (inside && !seen[n] && (*mask)[n] > 0.5f) { seen[n] = 1u; todo.push_back(n); }
            };
            visit(x > 0, k - 1);
            visit(x < 255u, k + 1);
            visit(y > 0, k - 256u);
            visit(y < 255u, k + 256u);
        }
    }
    require(parts == 1, "the road is cut into " + std::to_string(parts) + " parts");
}

void tiles_go_to_the_folder_asked_for() {
    const TemporaryDirectory dir("seedxel_core_test");
    mcp::Session s;
    graph::Graph tile;
    tile.set_output_node(tile.add_node("terrain.generate_gpu", s.registry()));
    graph::TiledWorldConfig cfg;
    cfg.tiles_x = 2;
    cfg.tiles_y = 1;
    cfg.tile_resolution = 32;
    const auto folder = dir.path() / path_from_utf8("tuiles_\xC3\xA9t\xC3\xA9_\xE4\xB8\x96");
    cfg.output_dir = path_to_utf8(folder);
    const auto rep = graph::execute_tiled_world(tile, s.registry(), s.eval_context(), cfg);
    require(rep.ok, rep.error);
    require(std::filesystem::exists(folder / "world_tiles.json") && std::filesystem::exists(path_from_utf8(rep.manifest_path)), "the manifest is somewhere else");
    require(std::filesystem::exists(path_from_utf8(rep.tiles.at(1).exr_path)), "the reported tile does not exist");
    std::string error;
    require(write_file(path_to_utf8(dir.path() / "taken"), "x", &error), error);
    cfg.output_dir = path_to_utf8(dir.path() / "taken");
    const auto refused = graph::execute_tiled_world(tile, s.registry(), s.eval_context(), cfg);
    require(!refused.ok && !refused.error.empty(), "a folder that cannot be created was not reported");
}

void every_prototype_shows_in_the_preview() {
    GeometryContainer geo;
    auto field = std::make_shared<Heightfield>();
    field->width = field->height = 64;
    field->world_size_x = field->world_size_z = 64.0f;
    field->set_layer("height", std::vector<float>(64u * 64u, 1.0f));
    geo.heightfield = field;
    const auto draw = [&] {
        std::vector<uint8_t> px;
        uint32_t w = 0, h = 0;
        std::string error;
        require(graph::render_geometry_preview_rgba8(geo, graph::EvalContext{}, w, h, px, nullptr, nullptr, &error), error);
        return px;
    };
    const auto bare = draw();
    for (const char* category : {"canopy_tree", "understory_shrub", "rock", "dead_tree", "stump", "fallen_log"}) {
        auto inst = std::make_shared<InstanceSet>();
        InstancePrototype proto;
        proto.id = 57; // Not one of the ids of foliage.ecosystem
        proto.name = category;
        proto.category = category;
        inst->prototypes.push_back(proto);
        inst->positions = {{32.0f, 1.0f, 32.0f}};
        inst->prototype_ids = {57u};
        geo.instances = inst;
        require(draw() != bare, std::string("a ") + category + " is invisible in the preview");
    }
}

void extreme_parameters_give_finite_results() {
    mcp::Session s;
    auto& g = s.graph();
    const auto terrain = g.add_node("terrain.generate_gpu", s.registry());
    g.set_param(terrain, "width", int64_t{32});
    g.set_param(terrain, "height", int64_t{32});
    for (const char* name : {"scale", "bias", "min_clamp", "input_min", "input_max", "power"}) {
        for (const double v : {1e300, -1e300}) {
            const auto n = g.add_node("terrain.remap", s.registry());
            g.set_param(n, name, v);
            g.connect(terrain, 0, n, 0);
            const auto rep = s.cook(n);
            require(rep.ok, rep.error);
            for (const float h : *rep.output.heightfield->layer("height")) require(std::isfinite(h), std::string("terrain.remap ") + name);
        }
    }
    for (const char* name : {"size_x", "size_y", "size_z"}) {
        const auto box = g.add_node("mesh.primitive", s.registry());
        g.set_param(box, name, 1e300);
        const auto rep = s.cook(box);
        require(rep.ok, rep.error);
        for (const auto& p : *rep.output.mesh->positions) require(std::isfinite(p.x + p.y + p.z), std::string("mesh.primitive ") + name);
    }
    const auto box = g.add_node("mesh.primitive", s.registry());
    const auto soft = g.add_node("sim.neural_softbody", s.registry());
    g.set_param(soft, "wind_push_m", 1e300);
    g.connect(box, 0, soft, 0);
    const auto rep = s.cook(soft);
    require(rep.ok, rep.error);
    for (const auto& p : *rep.output.mesh->positions) require(std::isfinite(p.x + p.y + p.z), "sim.neural_softbody wind_push_m");
}

void damaged_shader_cache_is_compiled_again() {
    const TemporaryDirectory dir("seedxel_core_test");
    const gpu::SlangCompiler slang({}, path_to_utf8(dir.path()));
    const std::string source = "[[vk::binding(0,0)]] RWStructuredBuffer<float> data;\n[shader(\"compute\")] [numthreads(8,1,1)]\n"
                               "void computeMain(uint3 id : SV_DispatchThreadID) { data[id.x] = data[id.x] * 2.0f + 1.0f; }\n";
    const auto first = slang.compile_source_to_spirv(source);
    if (!first.ok) {
        std::printf("         skipped, no slangc here: %s\n", first.diagnostics.c_str());
        return;
    }
    const auto again = slang.compile_source_to_spirv(source);
    require(again.ok && again.from_cache && again.spirv == first.spirv, "the compiled shader was not kept");
    std::filesystem::path cached;
    int files = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir.path())) { cached = e.path(); ++files; }
    require(files == 1, "the cache folder holds " + std::to_string(files) + " files instead of one");
    // Cut at any place, as left by a full disk or a crash.
    for (std::uintmax_t size = first.spirv.size() * 4u; size > 0;) {
        size -= 4u;
        std::filesystem::resize_file(cached, size);
        std::vector<uint32_t> words;
        std::string error;
        require(!gpu::SlangCompiler::load_spirv_file(path_to_utf8(cached), words, &error) && !error.empty(),
                "a shader cut after " + std::to_string(size) + " bytes was accepted");
        if (size == first.spirv.size() / 2u * 4u) break;
    }
    const auto repaired = slang.compile_source_to_spirv(source);
    require(repaired.ok && !repaired.from_cache && repaired.spirv == first.spirv, "a damaged shader was reused");
}

void processes_get_exact_arguments_and_are_stopped() {
    const std::string python = SEEDXEL_PYTHON_EXE;
    const std::string odd = "a \"b\" c\\ & echo %PATH% \xC3\xA9";
    const auto echo = run_process(python, {"-X", "utf8", "-c", "import sys; sys.stdout.write(sys.argv[1])", odd}, std::chrono::seconds(30));
    require(echo.ok() && echo.output == odd, "argument changed: " + echo.output + echo.error);
    const auto start = std::chrono::steady_clock::now();
    const auto slow = run_process(python, {"-c", "import subprocess,sys; subprocess.run([sys.executable,'-c','import time; time.sleep(60)'])"}, std::chrono::milliseconds(1500));
    require(slow.timed_out && std::chrono::steady_clock::now() - start < std::chrono::seconds(20), "the timeout did not stop the process tree");
    require(!run_process("no_such_program_seedxel", {}, std::chrono::seconds(1)).started, "a missing program started");
}

void endless_wrangle_script_is_stopped() {
    mcp::Session s;
    auto& g = s.graph();
    const auto a = g.add_node("terrain.generate_gpu", s.registry());
    const auto b = g.add_node("python.wrangle", s.registry());
    g.set_param(a, "width", int64_t{64});
    g.set_param(a, "height", int64_t{64});
    g.set_param(b, "code", std::string("while True: pass"));
    g.set_param(b, "timeout_s", 1.5);
    g.connect(a, 0, b, 0);
    const auto rep = s.cook(b);
    require(!rep.ok && rep.error.find("timeout") != std::string::npos, "expected a timeout, got: " + rep.error);
}

void wrangle_script_cannot_resize_the_terrain() {
    mcp::Session s;
    auto& g = s.graph();
    const auto a = g.add_node("terrain.generate_gpu", s.registry());
    const auto b = g.add_node("python.wrangle", s.registry());
    g.set_param(a, "width", int64_t{32});
    g.set_param(a, "height", int64_t{32});
    g.set_param(b, "code", std::string("heights = heights[:100]"));
    g.connect(a, 0, b, 0);
    const auto rep = s.cook(b);
    require(!rep.ok && rep.error.find("1024") != std::string::npos, "expected a size error, got: " + rep.error);
}

} // namespace

int main(int argc, char** argv) {
    return sx::test::run_cases({
        {"rejected_connection_keeps_links", rejected_connection_keeps_links},
        {"invalid_edits_and_json_are_refused", invalid_edits_and_json_are_refused},
        {"undo_reuses_cooked_results", undo_reuses_cooked_results},
        {"deleted_export_is_written_again", deleted_export_is_written_again},
        {"nothing_computed_from_an_uncacheable_result_is_reused", nothing_computed_from_an_uncacheable_result_is_reused},
        {"assets_follow_their_files_and_report_their_faults", assets_follow_their_files_and_report_their_faults},
        {"drawn_road_is_one_corridor", drawn_road_is_one_corridor},
        {"tiles_go_to_the_folder_asked_for", tiles_go_to_the_folder_asked_for},
        {"every_prototype_shows_in_the_preview", every_prototype_shows_in_the_preview},
        {"extreme_parameters_give_finite_results", extreme_parameters_give_finite_results},
        {"damaged_shader_cache_is_compiled_again", damaged_shader_cache_is_compiled_again},
        {"wrangle_script_cannot_resize_the_terrain", wrangle_script_cannot_resize_the_terrain},
        {"processes_get_exact_arguments_and_are_stopped", processes_get_exact_arguments_and_are_stopped},
        {"endless_wrangle_script_is_stopped", endless_wrangle_script_is_stopped},
        {"parallel_for_covers_every_item_once", parallel_for_covers_every_item_once},
    }, argc, argv);
}
