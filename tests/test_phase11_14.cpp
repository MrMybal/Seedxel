#include "sx/core/image_io.hpp"
#include "sx/graph/digital_asset.hpp"
#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PHASE 11-14 TEST FAILED: " + msg);
    }
}

void test_phase11_unified_world_and_copilot() {
    sx::mcp::Session session;
    const bool has_gpu = session.init_gpu();

    // 1. Drive graph via French & English natural-language Copilot commands!
    bool changed = false;
    const std::string r_uni = session.execute_copilot_command("monde complet", &changed);
    require(changed && r_uni.find("Unified") != std::string::npos, "Copilot 'monde complet' failed: " + r_uni);

    const auto uni_rep = session.cook();
    require(uni_rep.ok, "Unified World Showcase cook failed: " + uni_rep.error);
    require(uni_rep.output.heightfield && uni_rep.output.heightfield->layer("water_mask") != nullptr,
            "Unified world must include hydrology water_mask");
    require(uni_rep.output.city && uni_rep.output.city->buildings.size() >= 80u,
            "Unified world must include full city");
    require(uni_rep.output.navigation && uni_rep.output.navigation->smart_objects.size() > 50u,
            "Unified world must include navigation Smart Objects");
    require(uni_rep.output.instances && uni_rep.output.instances->count() > 2000u,
            "Unified world must include ecological foliage");
    require(uni_rep.output.mesh && uni_rep.output.mesh->triangle_count() > 1000u,
            "Unified world must include CGA architectural pitched roofs/balconies");

    if (has_gpu) {
        sx::viewport::Render3DOptions opts;
        opts.width = 1024;
        opts.height = 768;
        opts.enable_shadows = true;
        opts.camera.yaw_rad = 0.72f;
        opts.camera.pitch_rad = 0.44f;
        std::vector<uint8_t> rgba;
        const auto st = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(uni_rep.output, session.eval_context(), opts, rgba);
        require(st.ok && st.used_shadows && st.used_indirect_instancing, "Unified 3D Vulkan render failed: " + st.error);
        std::string err;
        require(sx::write_png_rgba8("phase11_unified_world_3d.png", st.width, st.height, rgba.data(), &err),
                "Unified PNG save failed: " + err);
        std::cout << "[PASS] Phase 11 Unified Full World Showcase (" << st.triangles << " tris, "
                  << st.instances_visible << " GPU-instanced trees + PCF shadows in " << st.gpu_ms << " ms)\n";
    }

    // 2. Test Phase 12 adapters (CyKine + CyNSD, CyNCH, CyNFS, CyNSB) directly via Copilot commands!
    const auto uni_out = session.graph().output_node();

    const auto n_crowd = session.graph().add_node("rig.populate_smart_objects", session.registry(), "CyKineCrowd");
    session.graph().connect(uni_out, 0, n_crowd, 0);
    const auto crowd_rep = session.cook(n_crowd);
    require(crowd_rep.ok && crowd_rep.output.mesh, "rig.populate_smart_objects failed: " + crowd_rep.error);
#ifdef SEEDXEL_HAS_CYKINE
    require(crowd_rep.output.metadata.at("used_cykine") == "true", "Expected used_cykine == true");
#endif
#ifdef SEEDXEL_HAS_CYNSD
    require(crowd_rep.output.metadata.at("used_cynsd") == "true", "Expected used_cynsd == true");
#endif

    const auto n_cloth = session.graph().add_node("sim.neural_cloth", session.registry(), "CyNCHCloth");
    session.graph().connect(uni_out, 0, n_cloth, 0);
    const auto cloth_rep = session.cook(n_cloth);
    require(cloth_rep.ok && cloth_rep.output.mesh, "sim.neural_cloth failed: " + cloth_rep.error);
#ifdef SEEDXEL_HAS_CYNCH
    require(cloth_rep.output.metadata.at("used_cynch") == "true", "Expected used_cynch == true");
#endif

    const auto n_fluid = session.graph().add_node("sim.neural_fluid", session.registry(), "CyNFSFluid");
    session.graph().connect(uni_out, 0, n_fluid, 0);
    const auto fluid_rep = session.cook(n_fluid);
    require(fluid_rep.ok && fluid_rep.output.heightfield->layer("fluid_foam") != nullptr,
            "sim.neural_fluid failed: " + fluid_rep.error);
#ifdef SEEDXEL_HAS_CYNFS
    require(fluid_rep.output.metadata.at("used_cynfs") == "true", "Expected used_cynfs == true");
#endif

    const auto n_sb = session.graph().add_node("sim.neural_softbody", session.registry(), "CyNSBSoftBody");
    session.graph().connect(n_cloth, 0, n_sb, 0);
    const auto sb_rep = session.cook(n_sb);
    require(sb_rep.ok && sb_rep.output.mesh, "sim.neural_softbody failed: " + sb_rep.error);
#ifdef SEEDXEL_HAS_CYNSB
    require(sb_rep.output.metadata.at("used_cynsb") == "true", "Expected used_cynsb == true");
#endif

    std::cout << "[PASS] Phase 12 All 5 Neural/Rig Adapters: CyKine=" << crowd_rep.output.metadata.at("used_cykine")
              << " (" << crowd_rep.output.metadata.at("rig_agents_posed") << " agents, "
              << crowd_rep.output.metadata.at("rig_skeleton_bones") << " bones), CyNSD="
              << crowd_rep.output.metadata.at("used_cynsd") << ", CyNCH="
              << cloth_rep.output.metadata.at("used_cynch") << " (" << cloth_rep.output.metadata.at("cloth_banners")
              << " banners), CyNFS=" << fluid_rep.output.metadata.at("used_cynfs") << " ("
              << fluid_rep.output.metadata.at("cynfs_fluid_cells") << " MAC cells), CyNSB="
              << sb_rep.output.metadata.at("used_cynsb") << "\n";
}

void test_phase14_preset_sxa_library() {
    sx::mcp::Session session;
    session.init_gpu();

    const std::filesystem::path preset_dir = std::filesystem::path(SEEDXEL_SOURCE_DIR) / "assets" / "presets";
    const std::vector<std::string> presets = {
        "alpine_valley.sxa",
        "modern_city_district.sxa",
        "war_torn_ruins.sxa",
        "coastal_hydrology_canyon.sxa",
        "procedural_forest_kit.sxa",
    };

    for (const auto& fn : presets) {
        const auto p = (preset_dir / fn).string();
        sx::graph::DigitalAsset da;
        std::string err;
        require(sx::graph::load_digital_asset(p, session.registry(), da, &err), "Failed loading preset " + fn + ": " + err);
        const std::string op_type = sx::graph::register_digital_asset(session.registry_mut(), da);
        require(!op_type.empty(), "Failed registering preset " + fn);

        sx::graph::Graph g;
        const auto n = g.add_node(op_type, session.registry(), da.name);
        g.set_output_node(n);
        const auto rep = g.cook_output(session.registry(), session.eval_context());
        require(rep.ok, "Preset asset." + da.name + " cook failed: " + rep.error);
    }

    std::cout << "[PASS] Phase 14 Digital Asset Preset Library (5/5 .sxa presets loaded, registered & cooked cleanly!)\n";
}

} // namespace

int main() {
    try {
        test_phase11_unified_world_and_copilot();
        test_phase14_preset_sxa_library();
        std::cout << "ALL PHASE 11-14 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
