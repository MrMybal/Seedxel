#include "sx/io/exchange.hpp"
#include "sx/mcp/session.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 3 TEST FAILED: " + msg);
    }
}

void test_full_city_km_to_cm_and_navigation() {
    sx::mcp::Session session;
    session.init_gpu();
    session.create_city_demo_graph();

    const auto report = session.cook();
    require(report.ok, "Full City A-to-Z demo cook failed: " + report.error);

    // 1. Buildings + Coherent Interiors + Furniture
    require(report.output.city && !report.output.city->empty(), "CityLayout must contain buildings");
    const auto& city = *report.output.city;
    require(city.buildings.size() >= 15, "Expected >= 15 buildings in city, got " + std::to_string(city.buildings.size()));
    require(city.total_rooms() >= city.buildings.size() * 4, "Every building must have multi-room coherent floorplans");
    require(city.total_furniture() > 50, "Interior rooms must be populated with furniture");
    require(city.window_partition_conflicts == 0,
            "Coherent exterior/interior grid violated! Window-partition conflicts=" +
                std::to_string(city.window_partition_conflicts));

    // 2. Multi-agent Navigation & Smart Objects + 100% reachability!
    require(report.output.navigation && !report.output.navigation->empty(), "NavigationGraph must be built");
    const auto& nav = *report.output.navigation;
    require(nav.total_entrances == city.buildings.size(), "Every building must have a nav entrance");
    require(nav.reachable_entrances == nav.total_entrances,
            "All building entrances must be reachable from sidewalks (" +
                std::to_string(nav.reachable_entrances) + "/" + std::to_string(nav.total_entrances) + ")");
    require(nav.reachable_rooms == nav.total_rooms && nav.total_rooms > 0,
            "All interior rooms (including upper floors via stairwells) must be reachable (" +
                std::to_string(nav.reachable_rooms) + "/" + std::to_string(nav.total_rooms) + ")");
    require(!nav.smart_objects.empty(), "Smart Objects (benches, doors, shops, cover) must be generated");

    // 3. Centimeter-Scale Micro-Details (wind-swept leaves, puddles, urban clutter)
    require(report.output.micro_details && !report.output.micro_details->empty(), "MicroDetailSet must be populated");
    const auto& md = *report.output.micro_details;
    require(md.count_by_kind(sx::MicroDetailKind::FallenLeaf) > 500, "Wind-swept fallen leaves must be generated");
    require(md.count_by_kind(sx::MicroDetailKind::Puddle) > 0, "Puddles in concave basins must be generated");
    require(md.count_by_kind(sx::MicroDetailKind::UrbanTrash) > 0, "Urban micro-props near benches/bins must be generated");
    require(report.output.heightfield->layer("leaf_density") != nullptr, "leaf_density mask must be generated for runtime scatter");

    // 4. City Mesh -> MeshShade GLB export
    const auto n_mesh = session.graph().add_node("city.to_mesh", session.registry(), "CityMesh");
    session.graph().connect(report.target_node, 0, n_mesh, 0);
    const auto mesh_rep = session.cook(n_mesh);
    require(mesh_rep.ok && mesh_rep.output.mesh && mesh_rep.output.mesh->triangle_count() > 5000,
            "city.to_mesh must produce substantial exterior+interior geometry");

    const auto city_glb = (std::filesystem::temp_directory_path() / "seedxel_phase3_city.glb").string();
    std::string err;
    require(sx::io::write_mesh_glb(city_glb, *mesh_rep.output.mesh, &err), "City GLB export failed: " + err);

    std::cout << "[PASS] Full City A->Z (Buildings=" << city.buildings.size()
              << ", Rooms=" << city.total_rooms() << ", Furniture=" << city.total_furniture()
              << ", WindowConflicts=0 | Nav=" << nav.reachable_rooms << "/" << nav.total_rooms
              << " rooms reachable, SmartObjects=" << nav.smart_objects.size()
              << " | MicroDetails=" << md.count() << " [leaves=" << md.count_by_kind(sx::MicroDetailKind::FallenLeaf)
              << "] | CityMesh=" << mesh_rep.output.mesh->triangle_count() << " tris)\n";
}

void test_fracture_and_rbd_destruction() {
    sx::mcp::Session session;
    session.init_gpu();
    session.create_city_demo_graph();
    const auto city_rep = session.cook();
    require(city_rep.ok, "City cook before destruction failed");

    const auto n_destr = session.graph().add_node("physics.fracture_and_destroy", session.registry(), "Collapse");
    session.graph().set_param(n_destr, "blast_force", 220000.0);
    session.graph().set_param(n_destr, "sim_frames", int64_t{90});
    session.graph().connect(city_rep.target_node, 0, n_destr, 0);

    const auto d_rep = session.cook(n_destr);
    require(d_rep.ok && d_rep.output.destruction, "physics.fracture_and_destroy failed: " + d_rep.error);
    const auto& ds = *d_rep.output.destruction;
    require(ds.pieces.size() > 40, "Expected > 40 fractured pieces");
    require(ds.broken_constraint_count() > 5, "Blast must break glue constraints");
    require(!ds.debris_positions.empty(), "Broken seams must emit secondary rubble debris");
    require(ds.frame_transforms.size() == ds.pieces.size() * ds.sim_frames, "Per-frame sim cache size mismatch");
    require(ds.baked_ruins_mesh && ds.baked_ruins_mesh->triangle_count() > 500, "Baked ruins mesh must exist");

    // Verify dynamic pieces actually moved/fell under gravity while anchored base stayed put!
    std::size_t moved_pieces = 0;
    std::size_t anchored_standing = 0;
    for (const auto& p : ds.pieces) {
        const sx::Vec3f diff = p.final_pos - p.initial_pos;
        const float dist = std::sqrt(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);
        if (dist > 0.25f) ++moved_pieces;
        if (p.is_static_anchor && dist < 1e-4f) ++anchored_standing;
    }
    require(moved_pieces > 5,
            "Dynamic fractured pieces must displace under blast + gravity (moved=" + std::to_string(moved_pieces) +
                ", broken=" + std::to_string(ds.broken_constraint_count()) + "/" + std::to_string(ds.constraints.size()) +
                ", pieces=" + std::to_string(ds.pieces.size()) + ")");
    require(anchored_standing > 0, "Static foundation anchor pieces must remain standing");

    const auto ruins_glb = (std::filesystem::temp_directory_path() / "seedxel_phase3_ruins.glb").string();
    std::string err;
    require(sx::io::write_mesh_glb(ruins_glb, *ds.baked_ruins_mesh, &err), "Ruins GLB export failed: " + err);

    // Verify advanced 3D Voronoi fracture telemetry (interior cut relief, convex hulls, bent rebar, dynamic re-fracture!)
    require(ds.interior_cut_triangles > 200u, "Expected rough interior fracture cut triangles > 200");
    require(ds.rebar_bar_count > 0u, "Concrete fracture must emit exposed bent steel rebar rods");
    require(!ds.pieces[0].convex_hull_points.empty(), "Each Voronoi shard must expose convex_hull_points for UE5 Chaos");
#ifdef SEEDXEL_HAS_CYPHYS
    require(ds.impact_refracture_events > 0u,
            "Dynamic CyPhys RBD collapse must trigger >= 1 mid-sim impact re-fracture event");
#endif

    // Verify Animated OpenUSD (.usda TimeSamples) + UE5 Rigid-Body VAT Pack exporter!
    const auto anim_prefix = (std::filesystem::temp_directory_path() / "seedxel_phase3_rbd").string();
    const auto n_exp = session.graph().add_node("physics.export_destruction_anim", session.registry(), "ExportAnim");
    session.graph().set_param(n_exp, "output_prefix", anim_prefix);
    session.graph().connect(n_destr, 0, n_exp, 0);
    const auto exp_rep = session.cook(n_exp);
    require(exp_rep.ok, "physics.export_destruction_anim failed: " + exp_rep.error);
    const std::string usda_path = exp_rep.output.metadata.at("exported_anim_usda");
    const std::string vat_pos = exp_rep.output.metadata.at("exported_vat_pos");
    const std::string vat_rot = exp_rep.output.metadata.at("exported_vat_rot");
    const std::string vat_meta = exp_rep.output.metadata.at("exported_vat_meta");
    const std::string vat_glb = exp_rep.output.metadata.at("exported_vat_rest_glb");
    require(std::filesystem::exists(usda_path) && std::filesystem::file_size(usda_path) > 5000u, "Animated USD missing");
    require(std::filesystem::exists(vat_pos) && std::filesystem::exists(vat_rot) &&
                std::filesystem::exists(vat_meta) && std::filesystem::exists(vat_glb),
            "UE5 VAT pack files missing");
    {
        std::ifstream uf(usda_path);
        std::string hdr(512, '\0');
        uf.read(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        require(hdr.find("startTimeCode = 0") != std::string::npos && hdr.find("endTimeCode") != std::string::npos,
                "Animated USD must contain TimeSamples header");
    }

    // Verify all 3 additional Material Fracture patterns (anisotropic wood splinters, radial spiderweb glass, running-bond brick)
    // plus direct arbitrary PolyMesh fracture (use_input_mesh = 1)!
    for (const std::string& mat_mode : {std::string("wood"), std::string("glass"), std::string("brick")}) {
        const auto n_mf = session.graph().add_node("physics.material_fracture", session.registry(), "MF_" + mat_mode);
        session.graph().set_param(n_mf, "material", mat_mode);
        session.graph().set_param(n_mf, "piece_count", int64_t{48});
        session.graph().set_param(n_mf, "use_input_mesh", int64_t{mat_mode == "wood" ? 1 : 0});
        session.graph().connect(mat_mode == "wood" ? n_destr : city_rep.target_node, 0, n_mf, 0);
        const auto mf_rep = session.cook(n_mf);
        require(mf_rep.ok && mf_rep.output.destruction && mf_rep.output.destruction->pieces.size() >= 12u &&
                    mf_rep.output.destruction->interior_cut_triangles > 40u,
                "physics.material_fracture failed for material=" + mat_mode + ": " + mf_rep.error);
    }

    std::cout << "[PASS] 3D Voronoi Material Fracture & Dynamic RBD (Pieces=" << ds.pieces.size()
              << ", BrokenConstraints=" << ds.broken_constraint_count() << "/" << ds.constraints.size()
              << ", DynamicReFractures=" << ds.impact_refracture_events
              << ", InteriorCutTris=" << ds.interior_cut_triangles
              << ", RebarRods=" << ds.rebar_bar_count
              << ", Displaced=" << moved_pieces << ", Debris=" << ds.debris_positions.size()
              << ", RuinsMesh=" << ds.baked_ruins_mesh->triangle_count() << " tris + Animated USD & UE5 VAT)\n";
}

} // namespace

int main() {
    try {
        test_full_city_km_to_cm_and_navigation();
        test_fracture_and_rbd_destruction();
        std::cout << "ALL PHASE 3 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
