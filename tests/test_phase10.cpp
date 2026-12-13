#include "sx/mcp/session.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 10 TEST FAILED: " + msg);
    }
}

void test_nondestructive_overrides_and_undo_redo() {
    sx::mcp::Session session;
    session.init_gpu();

    // 1. Build graph with non-destructive override.paint_mask + override.spline_edit
    const auto n_gen = session.graph().add_node("terrain.generate_gpu", session.registry(), "Terrain");
    session.graph().set_param(n_gen, "width", int64_t{128});
    session.graph().set_param(n_gen, "height", int64_t{128});
    session.graph().set_param(n_gen, "seed", int64_t{100});

    const auto n_paint = session.graph().add_node("override.paint_mask", session.registry(), "ArtistSculpt");
    session.graph().set_param(n_paint, "strokes_json",
                              std::string(R"([{"u":0.5,"v":0.5,"radius":0.12,"value":1.0,"height_delta":35.0}])"));
    const auto n_spl = session.graph().add_node("override.spline_edit", session.registry(), "ArtistRoad");
    session.graph().set_param(n_spl, "points_json", std::string("[[0.1,0.5],[0.5,0.5],[0.9,0.5]]"));

    session.graph().connect(n_gen, 0, n_paint, 0);
    session.graph().connect(n_paint, 0, n_spl, 0);
    session.graph().set_output_node(n_spl);

    sx::graph::GraphHistory history;
    history.reset(session.graph());

    const auto r1_raw = session.cook(n_gen);
    const auto r1_out = session.cook(n_spl);
    require(r1_raw.ok && r1_out.ok, "Initial override cook failed");

    auto raw_h1 = sx::graph::resolve_heightfield_cpu(*r1_raw.output.heightfield, "height", session.eval_context());
    auto out_h1 = sx::graph::resolve_heightfield_cpu(*r1_out.output.heightfield, "height", session.eval_context());
    const std::size_t center_idx = 64u * 128u + 64u;
    require((*out_h1)[center_idx] - (*raw_h1)[center_idx] > 30.0f, "Artist sculpt height_delta must raise terrain center");
    require(r1_out.output.heightfield->layer("artist_mask") != nullptr, "Missing artist_mask layer");
    require(r1_out.output.heightfield->layer("road_mask") != nullptr, "Missing artist spline road_mask layer");
    require(r1_out.output.curves && r1_out.output.curves->edges.size() == 1u, "Artist spline must exist in CurveNetwork");

    // 2. Change upstream terrain seed -> non-destructive artist sculpt & spline MUST survive!
    session.graph().set_param(n_gen, "seed", int64_t{999});
    history.push(session.graph());

    const auto r2_raw = session.cook(n_gen);
    const auto r2_out = session.cook(n_spl);
    require(r2_raw.ok && r2_out.ok, "Recook after seed change failed");
    auto raw_h2 = sx::graph::resolve_heightfield_cpu(*r2_raw.output.heightfield, "height", session.eval_context());
    auto out_h2 = sx::graph::resolve_heightfield_cpu(*r2_out.output.heightfield, "height", session.eval_context());
    require(std::abs((*raw_h2)[center_idx] - (*raw_h1)[center_idx]) > 0.1f, "Upstream terrain must have changed");
    require((*out_h2)[center_idx] - (*raw_h2)[center_idx] > 30.0f, "Non-destructive artist sculpt must survive upstream recook!");

    // 3. Undo & Redo via GraphHistory!
    require(history.can_undo() && !history.can_redo(), "History state mismatch before undo");
    std::string err;
    require(history.undo(session.graph(), session.registry(), &err), "Undo failed: " + err);
    require(sx::graph::param_i64(*session.graph().find_node(n_gen), "seed") == 100, "Undo must restore seed=100");
    require(!history.can_undo() && history.can_redo(), "History state mismatch after undo");
    require(history.redo(session.graph(), session.registry(), &err), "Redo failed: " + err);
    require(sx::graph::param_i64(*session.graph().find_node(n_gen), "seed") == 999, "Redo must restore seed=999");

    std::cout << "[PASS] Phase 10 Non-Destructive Overrides (paint_mask + spline_edit survive recook) & GraphHistory Undo/Redo!\n";
}

} // namespace

int main() {
    try {
        test_nondestructive_overrides_and_undo_redo();
        std::cout << "ALL PHASE 10 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
