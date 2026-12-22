#include "test_support.hpp"

#include "sx/core/parallel.hpp"
#include "sx/core/paths.hpp"
#include "sx/core/process.hpp"
#include "sx/mcp/session.hpp"

#include <atomic>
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

} // namespace

int main(int argc, char** argv) {
    return sx::test::run_cases({
        {"rejected_connection_keeps_links", rejected_connection_keeps_links},
        {"invalid_edits_and_json_are_refused", invalid_edits_and_json_are_refused},
        {"undo_reuses_cooked_results", undo_reuses_cooked_results},
        {"deleted_export_is_written_again", deleted_export_is_written_again},
        {"processes_get_exact_arguments_and_are_stopped", processes_get_exact_arguments_and_are_stopped},
        {"endless_wrangle_script_is_stopped", endless_wrangle_script_is_stopped},
        {"parallel_for_covers_every_item_once", parallel_for_covers_every_item_once},
    }, argc, argv);
}
