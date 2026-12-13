#include "sx/io/exchange.hpp"
#include "sx/mcp/session.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 8 TEST FAILED: " + msg);
    }
}

void test_read_only_cyngine_adapters() {
    sx::mcp::Session session;
    session.init_gpu();
    session.create_city_demo_graph();

    // 1. Verify real CyVekyr ZoneGraph inside nav.build_city_graph
    const auto city_out = session.graph().output_node();
    const auto city_rep = session.cook();
    require(city_rep.ok && city_rep.output.navigation, "City cook failed: " + city_rep.error);
#ifdef SEEDXEL_HAS_CYVEKYR
    require(city_rep.output.navigation->used_cyvekyr, "Expected used_cyvekyr == true");
    require(city_rep.output.metadata.contains("cyvekyr_lanes"), "Missing cyvekyr_lanes metadata");
    std::cout << "[PASS] Real Read-Only CyVekyr ZoneGraph (" << city_rep.output.metadata.at("cyvekyr_lanes")
              << " lanes, " << city_rep.output.metadata.at("cyvekyr_connections") << " auto-connections, sample route "
              << city_rep.output.metadata.at("cyvekyr_sample_route_m") << " m)\n";
#endif

    // 2. Verify real Cyphys PhysicsWorld inside physics.fracture_and_destroy + physics.drop_to_ground
    const auto n_destr = session.graph().add_node("physics.fracture_and_destroy", session.registry(), "CyphysDestr");
    session.graph().connect(city_out, 0, n_destr, 0);
    const auto d_rep = session.cook(n_destr);
    require(d_rep.ok && d_rep.output.destruction, "Cyphys destruction failed: " + d_rep.error);
#ifdef SEEDXEL_HAS_CYPHYS
    require(d_rep.output.destruction->used_cyphys, "Expected used_cyphys == true");
    std::cout << "[PASS] Real Read-Only Cyphys 3D RBD Destruction (" << d_rep.output.destruction->pieces.size()
              << " rigid bodies, " << d_rep.output.destruction->broken_constraint_count() << " broken glue constraints)\n";
#endif

    const auto n_drop = session.graph().add_node("physics.drop_to_ground", session.registry(), "CyphysDrop");
    session.graph().connect(city_out, 0, n_drop, 0);
    const auto drop_rep = session.cook(n_drop);
    require(drop_rep.ok && drop_rep.output.points, "physics.drop_to_ground failed: " + drop_rep.error);
#ifdef SEEDXEL_HAS_CYPHYS
    require(drop_rep.output.metadata.at("drop_to_ground_cyphys") == "true", "Expected Cyphys settling");
    std::cout << "[PASS] Real Read-Only Cyphys physics.drop_to_ground (settled props onto terrain)\n";
#endif

    // 3. Verify real Cyprisme Meshlet clusterizer (mesh.build_meshlets)
    const auto n_ml = session.graph().add_node("mesh.build_meshlets", session.registry(), "CyprismeMeshlets");
    session.graph().connect(n_destr, 0, n_ml, 0);
    const auto ml_rep = session.cook(n_ml);
    require(ml_rep.ok, "mesh.build_meshlets failed: " + ml_rep.error);
#ifdef SEEDXEL_HAS_CYPRISM
    require(ml_rep.output.metadata.at("used_cyprism") == "true", "Expected used_cyprism == true");
    const std::size_t ml_cnt = std::stoull(ml_rep.output.metadata.at("meshlet_count"));
    require(ml_cnt > 10u, "Expected >10 Cyprisme meshlets");
    std::cout << "[PASS] Real Read-Only Cyprisme Meshlets (" << ml_cnt << " clusters, avg "
              << ml_rep.output.metadata.at("meshlet_avg_tris") << " tris/meshlet)\n";
#endif
}

void test_universal_3d_io_obj_usda_fbx_uasset() {
    sx::mcp::Session session;
    const auto n_prim = session.graph().add_node("mesh.primitive", session.registry(), "Sphere");
    session.graph().set_param(n_prim, "shape", std::string("sphere"));
    session.graph().set_param(n_prim, "segments", int64_t{16});
    session.graph().set_output_node(n_prim);
    const auto rep = session.cook();
    require(rep.ok && rep.output.mesh, "Primitive cook failed");

    const auto tmp = std::filesystem::temp_directory_path();
    const auto obj_path = (tmp / "seedxel_phase8_test.obj").string();
    const auto usda_path = (tmp / "seedxel_phase8_test.usda").string();
    const auto fbx_path = (tmp / "seedxel_phase8_test.fbx").string();
    const auto uasset_path = (tmp / "Content" / "Props" / "SM_SeedxelRock.uasset").string();

    // 1. OBJ round-trip
    std::string err;
    require(sx::io::write_mesh_universal(obj_path, *rep.output.mesh, &err), "OBJ write failed: " + err);
    sx::PolyMesh obj_loaded;
    require(sx::io::read_mesh_universal(obj_path, obj_loaded, &err), "OBJ read failed: " + err);
    require(obj_loaded.triangle_count() == rep.output.mesh->triangle_count(), "OBJ triangle count mismatch");

    // 2. OpenUSD ASCII (.usda) round-trip
    require(sx::io::write_mesh_universal(usda_path, *rep.output.mesh, &err), "USDA write failed: " + err);
    sx::PolyMesh usda_loaded;
    require(sx::io::read_mesh_universal(usda_path, usda_loaded, &err), "USDA read failed: " + err);
    require(usda_loaded.triangle_count() == rep.output.mesh->triangle_count(), "USDA triangle count mismatch");

    // 3. Minimal valid ASCII Autodesk FBX (.fbx) read via native ufbx!
    {
        std::ofstream f(fbx_path);
        f << "; FBX 7.4.0 project file\n"
          << "FBXHeaderExtension:  {\n"
          << "    FBXHeaderVersion: 1003\n"
          << "    FBXVersion: 7400\n"
          << "}\n"
          << "GlobalSettings:  {\n"
          << "    Version: 1000\n"
          << "    Properties70:  {\n"
          << "        P: \"UnitScaleFactor\", \"double\", \"Number\", \"\",100\n"
          << "    }\n"
          << "}\n"
          << "Objects:  {\n"
          << "    Geometry: 1001, \"Geometry::Quad\", \"Mesh\" {\n"
          << "        Vertices: *12 {\n"
          << "            a: 0,0,0, 100,0,0, 100,100,0, 0,100,0\n"
          << "        }\n"
          << "        PolygonVertexIndex: *4 {\n"
          << "            a: 0,1,2,-4\n"
          << "        }\n"
          << "    }\n"
          << "    Model: 1002, \"Model::QuadNode\", \"Mesh\" {\n"
          << "        Version: 232\n"
          << "    }\n"
          << "}\n"
          << "Connections:  {\n"
          << "    C: \"OO\",1001,1002\n"
          << "    C: \"OO\",1002,0\n"
          << "}\n";
    }
    sx::PolyMesh fbx_loaded;
    require(sx::io::read_mesh_universal(fbx_path, fbx_loaded, &err), "Native ufbx FBX read failed: " + err);
    require(fbx_loaded.triangle_count() == 2u, "FBX quad must triangulate to 2 triangles");

    // 4. Native Unreal Engine 5 .uasset package header inspector
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(uasset_path).parent_path(), ec);
    {
        std::ofstream u(uasset_path, std::ios::binary);
        auto wi32 = [&](int32_t v) { u.write(reinterpret_cast<const char*>(&v), 4); };
        auto wu32 = [&](uint32_t v) { u.write(reinterpret_cast<const char*>(&v), 4); };
        wu32(0x9E2A83C1u); // UE Package Tag
        wi32(-8);          // LegacyFileVersion (UE5)
        wi32(864);         // LegacyUE3Version
        wi32(522);         // FileVersionUE4
        wi32(1012);        // FileVersionUE5 (UE 5.5)
        wi32(0);           // FileVersionLicenseeUE
        wi32(0);           // CustomVersions count
        wi32(512);         // TotalHeaderSize
        const char folder[] = "None";
        wi32(5); u.write(folder, 5);
        wu32(0);           // PackageFlags
        wu32(42);          // NameCount
        wu32(128);         // NameOffset
    }
    sx::io::UAssetHeaderInfo uinfo;
    require(sx::io::inspect_uasset_header(uasset_path, uinfo, &err), "uasset header inspect failed: " + err);
    require(uinfo.valid_ue_package && uinfo.is_ue5 && uinfo.file_version_ue5 == 1012, "UE5 version mismatch");
    require(uinfo.soft_object_path == "/Game/Props/SM_SeedxelRock.SM_SeedxelRock",
            "SoftObjectPath mismatch: " + uinfo.soft_object_path);

    std::cout << "[PASS] Universal 3D I/O: OBJ (" << obj_loaded.triangle_count() << " tris), USDA ("
              << usda_loaded.triangle_count() << " tris), FBX via ufbx (" << fbx_loaded.triangle_count()
              << " tris), UE5 .uasset (" << uinfo.soft_object_path << ", UE5 v" << uinfo.file_version_ue5 << ")\n";
}

} // namespace

int main() {
    try {
        test_read_only_cyngine_adapters();
        test_universal_3d_io_obj_usda_fbx_uasset();
        std::cout << "ALL PHASE 8 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
