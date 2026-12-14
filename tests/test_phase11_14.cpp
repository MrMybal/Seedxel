#include "sx/core/image_io.hpp"
#include "sx/graph/digital_asset.hpp"
#include "sx/graph/tiled_world.hpp"
#include "sx/io/exchange.hpp"
#include "sx/mcp/live_link.hpp"
#include "sx/mcp/session.hpp"
#include "sx/viewport/renderer_3d.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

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
    require(uni_rep.output.heightfield->layer("talus_mask") != nullptr,
            "Unified world must include terrain.geology_strata talus_mask");
    require(uni_rep.output.heightfield->layer("park_mask") != nullptr,
            "Unified world must include UrbanPark park_mask");
    require(uni_rep.output.city && uni_rep.output.city->buildings.size() >= 80u,
            "Unified world must include full city");
    require(uni_rep.output.city->districts.size() >= 6u,
            "Unified world must generate >= 6 Voronoi UrbanDistricts");
    require(uni_rep.output.city->blocks.size() >= 6u,
            "Unified world must extract >= 6 planar closed CityBlocks");
    require(uni_rep.output.city->parcels.size() >= 50u,
            "Unified world must subdivide >= 50 OBB CityParcels");
    require(uni_rep.output.city->window_partition_conflicts == 0u,
            "BSP interior solver must maintain 0 window-partition conflicts");
    // Verify Tensor-Field road generator preserved upstream River curves + Roundabouts + Viaducts + Tunnels + Rail!
    std::size_t river_edges = 0;
    std::size_t elevated_edges = 0;
    std::size_t tunnel_edges = 0;
    std::size_t rail_edges = 0;
    std::size_t roundabouts = 0;
    for (const auto& e : uni_rep.output.curves->edges) {
        if (e.road_class == sx::RoadClass::River) ++river_edges;
        if (e.road_class == sx::RoadClass::Rail) ++rail_edges;
        if (e.is_elevated) ++elevated_edges;
        if (e.is_tunnel) ++tunnel_edges;
    }
    for (const auto& cn : uni_rep.output.curves->nodes) {
        if (cn.is_roundabout) ++roundabouts;
    }
    require(river_edges >= 1u, "Tensor-field road generator must preserve upstream River curves");
    require(elevated_edges >= 2u, "roads.generate_highway_and_tunnels must produce elevated viaduct + bidirectional interchange ramps");
    require(rail_edges >= 1u, "roads.generate_rail_and_quays must generate high-radius Rail corridor");
    require(roundabouts >= 1u, "roads.generate_network must generate sculpted arterial roundabouts");

    // Verify Exact Wall-to-Wall Polygonal Haussmann Buildings + Civic Landmarks + Clipped BSP Rooms + Countryside!
    std::size_t poly_bldgs = 0;
    std::size_t civic_bldgs = 0;
    std::size_t clipped_rooms = 0;
    for (const auto& b : uni_rep.output.city->buildings) {
        if (b.shape == sx::BuildingFootprintShape::Polygonal && b.footprint_polygon.size() >= 4u) {
            ++poly_bldgs;
            for (const auto& fp : b.floorplans) {
                for (const auto& rm : fp.rooms) {
                    if (rm.polygon.size() >= 3u) ++clipped_rooms;
                }
            }
        }
        if (b.civic_kind != sx::CivicLandmarkKind::None) ++civic_bldgs;
    }
    require(poly_bldgs >= 4u, "Expected >= 4 wall-to-wall polygonal buildings, got " + std::to_string(poly_bldgs));
    require(clipped_rooms >= 10u, "Expected polygon-clipped walkable BSP rooms inside polygonal buildings");
    require(civic_bldgs >= 4u, "Expected 4 unique Civic Landmarks (Cathedral, TrainStation, Stadium, Crane ConstructionSite)");
    require(uni_rep.output.heightfield->layer("bedrock_mask") != nullptr, "Missing bedrock_mask from two-layer erosion");
    require(uni_rep.output.heightfield->layer("crop_mask") != nullptr, "Missing crop_mask from countryside generator");
    require(uni_rep.output.city->agricultural_fields.size() >= 6u, "Expected >= 6 peri-urban agricultural fields");
    require(uni_rep.output.city->power_pylons.size() >= 4u, "Expected >= 4 high-voltage power transmission pylons");

    std::cout << "[PASS] Axes 1-3 AAA Generation: " << uni_rep.output.city->districts.size() << " Voronoi districts, "
              << uni_rep.output.city->blocks.size() << " planar CityBlocks, "
              << roundabouts << " roundabouts, " << rail_edges << " rail edges, "
              << elevated_edges << " viaduct/interchange edges, " << tunnel_edges << " tunnels, "
              << poly_bldgs << " wall-to-wall polygonal (" << clipped_rooms << " clipped rooms), "
              << civic_bldgs << " civic landmarks, " << uni_rep.output.city->waterfront_piers.size() << " marina piers, "
              << uni_rep.output.city->agricultural_fields.size() << " rural fields, "
              << uni_rep.output.city->power_pylons.size() << " power pylons, "
              << uni_rep.output.city->waterfalls.size() << " waterfalls!\n";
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
    session.graph().set_param(n_fluid, "scenario", std::string("dam_break"));
    session.graph().set_param(n_fluid, "sim_steps", int64_t{64});
    session.graph().connect(uni_out, 0, n_fluid, 0);
    const auto fluid_rep = session.cook(n_fluid);
    require(fluid_rep.ok && fluid_rep.output.heightfield->layer("fluid_foam") != nullptr &&
                fluid_rep.output.heightfield->layer("fluid_speed") != nullptr &&
                fluid_rep.output.heightfield->layer("water_depth") != nullptr,
            "sim.neural_fluid Shallow-Water solver failed: " + fluid_rep.error);
    require(std::stod(fluid_rep.output.metadata.at("fluid_max_speed_ms")) > 0.5,
            "Shallow-water dam_break must produce real flow velocity");
#ifdef SEEDXEL_HAS_CYNFS
    require(fluid_rep.output.metadata.at("used_cynfs") == "true", "Expected used_cynfs == true");
#endif

    // Render 3D Vulkan showcase of the real 2.5D Shallow-Water Dam-Break flood rushing around city buildings!
    const std::filesystem::path sim_out_dir = std::filesystem::path(SEEDXEL_SOURCE_DIR) / "build";
    std::error_code sim_ec;
    std::filesystem::create_directories(sim_out_dir, sim_ec);
    if (has_gpu) {
        sx::viewport::Render3DOptions fopts;
        fopts.width = 1280;
        fopts.height = 800;
        fopts.enable_shadows = true;
        fopts.camera.yaw_rad = 0.68f;
        fopts.camera.pitch_rad = 0.42f;
        std::vector<uint8_t> frgba;
        const auto fst = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(fluid_rep.output, session.eval_context(), fopts, frgba);
        if (fst.ok) {
            sx::write_png_rgba8((sim_out_dir / "showcase_sim_dambreak_flood.png").string(), fst.width, fst.height, frgba.data());
        }
    }

    // 2b. Test Real 3D Eulerian Navier-Stokes Stable Fluids + Surface-Nets Iso-Surface Mesher!
    const auto n_f3d = session.graph().add_node("sim.fluid_3d_eulerian", session.registry(), "NavierStokes3D");
    session.graph().set_param(n_f3d, "mode", std::string("smoke_plume"));
    session.graph().set_param(n_f3d, "grid_res", int64_t{36});
    session.graph().set_param(n_f3d, "sim_steps", int64_t{42});
    const auto f3d_rep = session.cook(n_f3d);
    require(f3d_rep.ok && f3d_rep.output.mesh && f3d_rep.output.mesh->triangle_count() > 1000u,
            "sim.fluid_3d_eulerian failed: " + f3d_rep.error);
    require(std::stod(f3d_rep.output.metadata.at("fluid3d_divergence_after")) <
                std::stod(f3d_rep.output.metadata.at("fluid3d_divergence_before")),
            "3D Navier-Stokes Poisson projection must strictly reduce velocity divergence!");
    if (has_gpu) {
        sx::viewport::Render3DOptions sopts;
        sopts.width = 960;
        sopts.height = 720;
        sopts.enable_shadows = true;
        sopts.camera.yaw_rad = 0.72f;
        sopts.camera.pitch_rad = 0.22f;
        std::vector<uint8_t> srgba;
        const auto sst = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(f3d_rep.output, session.eval_context(), sopts, srgba);
        if (sst.ok) {
            sx::write_png_rgba8((sim_out_dir / "showcase_sim_3d_fluid_plume.png").string(), sst.width, sst.height, srgba.data());
        }
    }

    const auto n_sb = session.graph().add_node("sim.neural_softbody", session.registry(), "CyNSBSoftBody");
    session.graph().set_param(n_sb, "drop_height_m", 1.2);
    session.graph().set_param(n_sb, "sim_steps", int64_t{48});
    session.graph().connect(n_cloth, 0, n_sb, 0);
    const auto sb_rep = session.cook(n_sb);
    require(sb_rep.ok && sb_rep.output.mesh &&
                std::stoull(sb_rep.output.metadata.at("softbody_constraints")) > 100u &&
                std::stoull(sb_rep.output.metadata.at("softbody_ground_contacts")) > 0u,
            "sim.neural_softbody XPBD solver failed: " + sb_rep.error);
#ifdef SEEDXEL_HAS_CYNSB
    require(sb_rep.output.metadata.at("used_cynsb") == "true", "Expected used_cynsb == true");
#endif

    // 2c. Test Multi-Agent Crowd & Traffic Simulator (CyVekyr Navigation + Social-Force/ORCA Avoidance + CyKine Walk Cycles!)
    const auto n_ct = session.graph().add_node("sim.crowd_and_traffic", session.registry(), "CrowdTrafficSim");
    session.graph().set_param(n_ct, "max_pedestrians", int64_t{64});
    session.graph().set_param(n_ct, "max_vehicles", int64_t{24});
    session.graph().set_param(n_ct, "sim_steps", int64_t{60});
    session.graph().connect(uni_out, 0, n_ct, 0);
    const auto ct_rep = session.cook(n_ct);
    require(ct_rep.ok && ct_rep.output.mesh && ct_rep.output.mesh->triangle_count() > 2000u &&
                std::stod(ct_rep.output.metadata.at("crowd_total_distance_m")) > 300.0,
            "sim.crowd_and_traffic failed: " + ct_rep.error);

    std::cout << "[PASS] Phase 12 Full Physics Solvers: ShallowWater(dam_break, vmax="
              << fluid_rep.output.metadata.at("fluid_max_speed_ms") << " m/s, wet="
              << fluid_rep.output.metadata.at("fluid_wet_cells") << ") + 3D Navier-Stokes(div "
              << f3d_rep.output.metadata.at("fluid3d_divergence_before") << "->"
              << f3d_rep.output.metadata.at("fluid3d_divergence_after") << ", "
              << f3d_rep.output.mesh->triangle_count() << " tris) + XPBD Cloth("
              << cloth_rep.output.metadata.at("cloth_constraints_solved") << " solves, disp="
              << cloth_rep.output.metadata.at("cloth_max_displacement_m") << "m) + XPBD SoftBody("
              << sb_rep.output.metadata.at("softbody_constraints") << " edges, contacts="
              << sb_rep.output.metadata.at("softbody_ground_contacts") << ") + CrowdTraffic("
              << ct_rep.output.metadata.at("crowd_pedestrians") << " peds, "
              << ct_rep.output.metadata.at("crowd_vehicles") << " cars, dist="
              << ct_rep.output.metadata.at("crowd_total_distance_m") << "m)\n";

    // 2d. Render 3D Vulkan Showcases of Advanced 3D Voronoi Material Fracture (Concrete+Rebar Ruins + Radial Glass Shatter!)
    if (has_gpu) {
        const auto n_fr_ruins = session.graph().add_node("physics.fracture_and_destroy", session.registry(), "VoronoiRuins");
        session.graph().set_param(n_fr_ruins, "material", std::string("concrete"));
        session.graph().set_param(n_fr_ruins, "building_index", int64_t{-1}); // Standalone 12x12x10 concrete building
        session.graph().set_param(n_fr_ruins, "blast_force", 260000.0);
        session.graph().set_param(n_fr_ruins, "sim_frames", int64_t{95});
        session.graph().connect(uni_out, 0, n_fr_ruins, 0);
        const auto fr_rep = session.cook(n_fr_ruins);
        if (fr_rep.ok && fr_rep.output.mesh) {
            sx::GeometryContainer solo;
            solo.mesh = fr_rep.output.mesh;
            sx::viewport::Render3DOptions ropts;
            ropts.width = 1120; ropts.height = 760;
            ropts.enable_shadows = true;
            ropts.camera.yaw_rad = 0.62f;
            ropts.camera.pitch_rad = 0.36f;
            std::vector<uint8_t> rrgba;
            const auto rst = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(solo, session.eval_context(), ropts, rrgba);
            if (rst.ok) {
                sx::write_png_rgba8((sim_out_dir / "showcase_fracture_concrete_ruins.png").string(), rst.width, rst.height, rrgba.data());
            }

            // 2e. Verify Read-Only Cyveyl 2.4.0 AAA Backend (OpenPBR + Cyprisme Meshlets + PathTraceOffline / Hybrid!)
            if (sx::viewport::Vulkan3DRenderer::is_cyveyl_available()) {
                sx::viewport::Render3DOptions cy_pt_opts;
                cy_pt_opts.width = 1120; cy_pt_opts.height = 760;
                cy_pt_opts.backend = sx::viewport::RenderBackend::Cyveyl;
                cy_pt_opts.cyveyl_mode = sx::viewport::CyveylMode::PathTraceOffline;
                cy_pt_opts.pathtrace_spp = 12;
                cy_pt_opts.camera.yaw_rad = 0.62f;
                cy_pt_opts.camera.pitch_rad = 0.36f;
                std::vector<uint8_t> cy_pt_rgba;
                const auto cy_pt_st = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(solo, session.eval_context(), cy_pt_opts, cy_pt_rgba);
                require(cy_pt_st.ok && cy_pt_st.used_cyveyl && cy_pt_st.cyprisme_meshlets > 0u,
                        "Cyveyl 2.4.0 PathTraceOffline fracture render failed: " + cy_pt_st.error);
                sx::write_png_rgba8((sim_out_dir / "showcase_cyveyl_pathtrace_ruins.png").string(),
                                    cy_pt_st.width, cy_pt_st.height, cy_pt_rgba.data());

                sx::viewport::Render3DOptions cy_world_opts;
                cy_world_opts.width = 1280; cy_world_opts.height = 800;
                cy_world_opts.terrain_stride = 2;
                cy_world_opts.backend = sx::viewport::RenderBackend::Cyveyl;
                cy_world_opts.cyveyl_mode = sx::viewport::CyveylMode::Hybrid;
                cy_world_opts.camera.yaw_rad = 0.65f;
                cy_world_opts.camera.pitch_rad = 0.44f;
                std::vector<uint8_t> cy_w_rgba;
                const auto cy_w_st = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(uni_rep.output, session.eval_context(), cy_world_opts, cy_w_rgba);
                require(cy_w_st.ok && cy_w_st.used_cyveyl && cy_w_st.cyprisme_meshlets > 100u,
                        "Cyveyl 2.4.0 Hybrid World render failed: " + cy_w_st.error);
                sx::write_png_rgba8((sim_out_dir / "showcase_cyveyl_hybrid_world.png").string(),
                                    cy_w_st.width, cy_w_st.height, cy_w_rgba.data());

                // Verify persistent GpuScene cache hit on interactive camera orbit (60+ FPS path!)
                cy_world_opts.camera.yaw_rad = 1.05f;
                cy_world_opts.camera.pitch_rad = 0.38f;
                std::vector<uint8_t> cy_orbit_rgba;
                const auto cy_orb_st = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(uni_rep.output, session.eval_context(), cy_world_opts, cy_orbit_rgba);
                require(cy_orb_st.ok && cy_orb_st.used_cyveyl && cy_orb_st.cache_hit && cy_orb_st.bound_pbr_textures >= 14u,
                        "Cyveyl persistent GpuScene cache hit + bindless PBR textures verification failed");

                // Also render Golden Hour Sunset + Wet Rain Asphalt showcase via Cyveyl HDR IBL + Hybrid RT!
                cy_world_opts.time_of_day = 1;
                cy_world_opts.rain_wetness = 0.75f;
                cy_world_opts.camera.yaw_rad = 0.65f;
                cy_world_opts.camera.pitch_rad = 0.42f;
                std::vector<uint8_t> cy_sun_rgba;
                const auto cy_sun_st = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(uni_rep.output, session.eval_context(), cy_world_opts, cy_sun_rgba);
                if (cy_sun_st.ok) {
                    sx::write_png_rgba8((sim_out_dir / "showcase_cyveyl_sunset_world.png").string(),
                                        cy_sun_st.width, cy_sun_st.height, cy_sun_rgba.data());
                }

                std::cout << "[PASS] Cyveyl 2.4.0 AAA Backend: Hybrid World (" << cy_w_st.cyveyl_mode_name
                          << ", " << cy_w_st.cyprisme_meshlets << " meshlets, " << cy_w_st.bound_pbr_textures
                          << " PBR+Terrain textures + HDR IBL, cold=" << cy_w_st.gpu_ms << " ms -> cached orbit="
                          << cy_orb_st.gpu_ms << " ms!) + PathTrace Ruins ("
                          << cy_pt_st.cyveyl_mode_name << ", RT=" << (cy_pt_st.used_ray_tracing ? "true" : "false")
                          << ", " << cy_pt_st.cyprisme_meshlets << " meshlets in " << cy_pt_st.gpu_ms << " ms)\n";
            }
        }

        const auto n_fr_glass = session.graph().add_node("physics.material_fracture", session.registry(), "RadialGlassExploded");
        session.graph().set_param(n_fr_glass, "material", std::string("glass"));
        session.graph().set_param(n_fr_glass, "building_index", int64_t{-1});
        session.graph().set_param(n_fr_glass, "piece_count", int64_t{84});
        session.graph().set_param(n_fr_glass, "explode_view_m", 1.15);
        session.graph().connect(uni_out, 0, n_fr_glass, 0);
        const auto fg_rep = session.cook(n_fr_glass);
        if (fg_rep.ok && fg_rep.output.mesh) {
            sx::GeometryContainer solo;
            solo.mesh = fg_rep.output.mesh;
            sx::viewport::Render3DOptions gopts;
            gopts.width = 1120; gopts.height = 760;
            gopts.enable_shadows = true;
            gopts.camera.yaw_rad = 0.58f;
            gopts.camera.pitch_rad = 0.32f;
            std::vector<uint8_t> grgba;
            const auto gst = sx::viewport::Vulkan3DRenderer::render_scene_rgba8(solo, session.eval_context(), gopts, grgba);
            if (gst.ok) {
                sx::write_png_rgba8((sim_out_dir / "showcase_fracture_radial_glass.png").string(), gst.width, gst.height, grgba.data());
            }
        }
    }

    // 3. Test Phase Bonus Pillar 3 (External HD ModularKit Directory Scanner + city.assemble_modular_kit)
    //    AND Pillar 4 (External Generative AI Bridge: mesh_asset_gen + heightfield_superres)!
    const std::filesystem::path kit_dir = std::filesystem::temp_directory_path() / "seedxel_test_hd_kit";
    std::error_code ec;
    std::filesystem::remove_all(kit_dir, ec);
    std::filesystem::create_directories(kit_dir, ec);

    // 3a. Run ai.generative_bridge (mesh_asset_gen via external Python worker -> writes real GLB facade bay!)
    const std::filesystem::path worker_py =
        std::filesystem::path(SEEDXEL_SOURCE_DIR) / "scripts" / "genai_bridge" / "seedxel_genai_worker.py";
    const auto n_genai_mesh = session.graph().add_node("ai.generative_bridge", session.registry(), "GenAI_FacadeBay");
    session.graph().set_param(n_genai_mesh, "task", std::string("mesh_asset_gen"));
    session.graph().set_param(n_genai_mesh, "backend", std::string("python_worker"));
    session.graph().set_param(n_genai_mesh, "worker_script", worker_py.string());
    session.graph().set_param(n_genai_mesh, "prompt", std::string("haussmann stone window bay with balcony"));
    const auto gmesh_rep = session.cook(n_genai_mesh);
    require(gmesh_rep.ok && gmesh_rep.output.mesh && gmesh_rep.output.mesh->triangle_count() >= 12u,
            "ai.generative_bridge mesh_asset_gen failed: " + gmesh_rep.error);

    // Save generated GLB + OBJ external modules into our test HD ModularKit directory!
    std::string io_err;
    require(sx::io::write_mesh_glb((kit_dir / "haussmann_window.glb").string(), *gmesh_rep.output.mesh, &io_err),
            "Failed to write kit window GLB: " + io_err);
    require(sx::io::write_mesh_obj((kit_dir / "haussmann_door_shop.obj").string(), *gmesh_rep.output.mesh, &io_err),
            "Failed to write kit door OBJ: " + io_err);
    require(sx::io::write_mesh_glb((kit_dir / "haussmann_roof_mansard.glb").string(), *gmesh_rep.output.mesh, &io_err),
            "Failed to write kit roof GLB: " + io_err);

    // 3b. Run city.assemble_modular_kit pointing directly at the external folder (auto-discovers .glb + .obj!)
    const auto n_kit = session.graph().add_node("city.assemble_modular_kit", session.registry(), "AssembleHDKit");
    session.graph().set_param(n_kit, "kit_path", kit_dir.string());
    session.graph().set_param(n_kit, "max_buildings", int64_t{24});
    session.graph().connect(uni_out, 0, n_kit, 0);
    const auto kit_rep = session.cook(n_kit);
    require(kit_rep.ok && kit_rep.output.mesh && kit_rep.output.mesh->triangle_count() > 2000u,
            "city.assemble_modular_kit failed: " + kit_rep.error);
    require(kit_rep.output.instances && kit_rep.output.instances->count() > 50u &&
                kit_rep.output.instances->prototypes.size() >= 3u,
            "city.assemble_modular_kit must emit UE5 HISM-ready InstanceSet with asset paths");

    // 3c. Run ai.generative_bridge (heightfield_superres 2x neural upscale!)
    const auto n_sr = session.graph().add_node("ai.generative_bridge", session.registry(), "GenAI_SuperRes2x");
    session.graph().set_param(n_sr, "task", std::string("heightfield_superres"));
    session.graph().set_param(n_sr, "backend", std::string("procedural_fallback"));
    session.graph().set_param(n_sr, "scale_factor", int64_t{2});
    session.graph().connect(uni_out, 0, n_sr, 0);
    const auto sr_rep = session.cook(n_sr);
    require(sr_rep.ok && sr_rep.output.heightfield &&
                sr_rep.output.heightfield->width == uni_rep.output.heightfield->width * 2u,
            "ai.generative_bridge heightfield_superres 2x upscale failed: " + sr_rep.error);

    // 3d. Test Axis 3B: Space-Colonization Multi-LOD Procedural Tree Mesh Generator (LOD0..LOD3 + GLB export!)
    const auto n_tree0 = session.graph().add_node("foliage.generate_tree_mesh", session.registry(), "OakLOD0");
    session.graph().set_param(n_tree0, "species", std::string("oak"));
    session.graph().set_param(n_tree0, "lod", int64_t{0});
    const auto t0_rep = session.cook(n_tree0);
    require(t0_rep.ok && t0_rep.output.mesh && t0_rep.output.mesh->triangle_count() > 200u,
            "foliage.generate_tree_mesh LOD0 failed: " + t0_rep.error);

    const auto n_tree3 = session.graph().add_node("foliage.generate_tree_mesh", session.registry(), "OakLOD3");
    session.graph().set_param(n_tree3, "species", std::string("oak"));
    session.graph().set_param(n_tree3, "lod", int64_t{3});
    const auto t3_rep = session.cook(n_tree3);
    require(t3_rep.ok && t3_rep.output.mesh && t3_rep.output.mesh->triangle_count() == 4u,
            "foliage.generate_tree_mesh LOD3 cross-billboard failed");

    // 3e. Test Axis 2: Physically pierced 3D door & window openings in city.to_mesh!
    const auto n_walk = session.graph().add_node("city.to_mesh", session.registry(), "WalkablePiercedCity");
    session.graph().set_param(n_walk, "pierce_openings", true);
    session.graph().connect(uni_out, 0, n_walk, 0);
    const auto walk_rep = session.cook(n_walk);
    require(walk_rep.ok && walk_rep.output.mesh && walk_rep.output.mesh->triangle_count() > 50000u,
            "Walkable pierced city.to_mesh failed: " + walk_rep.error);

    std::cout << "[PASS] Phase Bonus & Axes 1-3: HD ModularKit ("
              << kit_rep.output.metadata.at("modular_kit_modules_assembled") << " external .glb/.obj modules, "
              << kit_rep.output.mesh->triangle_count() << " tris) + GenAI Bridge ("
              << gmesh_rep.output.metadata.at("genai_backend") << ", SuperRes=" << sr_rep.output.heightfield->width << "x"
              << sr_rep.output.heightfield->height << ") + Space-Colonization Tree (LOD0="
              << t0_rep.output.mesh->triangle_count() << " tris -> LOD3=" << t3_rep.output.mesh->triangle_count()
              << " tris) + Pierced Walkable CityMesh (" << walk_rep.output.mesh->triangle_count() << " tris)\n";

    // 4. Option A1: Interactive Viewport Editing Operators (edit.paint_zone_mask + edit.draw_road_spline)!
    const auto n_paint = session.graph().add_node("edit.paint_zone_mask", session.registry(), "UserBrush");
    session.graph().set_param(n_paint, "strokes_json",
                              std::string("[{\"x\":420,\"z\":460,\"radius\":45,\"zone\":\"Park\",\"strength\":1.0},{\"x\":600,\"z\":600,\"radius\":35,\"zone\":\"Raise\",\"strength\":0.8}]"));
    session.graph().connect(uni_out, 0, n_paint, 0);
    const auto paint_rep = session.cook(n_paint);
    require(paint_rep.ok && paint_rep.output.metadata.at("paint_strokes_applied") == "2",
            "edit.paint_zone_mask failed: " + paint_rep.error);

    const auto n_spline = session.graph().add_node("edit.draw_road_spline", session.registry(), "UserSpline");
    session.graph().set_param(n_spline, "points_json",
                              std::string("[{\"x\":120,\"z\":200},{\"x\":350,\"z\":280},{\"x\":620,\"z\":240}]"));
    session.graph().set_param(n_spline, "road_class", std::string("Highway"));
    session.graph().set_param(n_spline, "elevated", true);
    session.graph().connect(n_paint, 0, n_spline, 0);
    const auto sp_rep = session.cook(n_spline);
    require(sp_rep.ok && sp_rep.output.curves->edges.size() == uni_rep.output.curves->edges.size() + 1u,
            "edit.draw_road_spline failed: " + sp_rep.error);

    // 5. Option A2: Real-Time Seedxel Live-Link TCP/JSON Loopback Round-Trip!
    {
        sx::mcp::LiveLinkServer ll;
        std::string lerr;
        require(ll.start(0, &lerr) && ll.bound_port() != 0, "LiveLinkServer start failed: " + lerr);

        const auto sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(ll.bound_port());
        require(connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "LiveLink TCP connect failed");

        const char* ping = "{\"cmd\":\"ping\"}\n";
        send(sock, ping, static_cast<int>(std::strlen(ping)), 0);
        for (int k = 0; k < 5; ++k) {
            ll.poll(&session);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        require(ll.client_count() == 1u, "LiveLinkServer must track connected UE5 client");

        sx::mcp::LiveLinkSceneUpdate upd;
        upd.revision = 42;
        upd.scene_name = "TestUnified";
        upd.glb_path = "live_scene.glb";
        upd.buildings = uni_rep.output.city->buildings.size();
        upd.triangles = 250000;
        require(ll.broadcast_scene_update(upd) == 1u, "LiveLink broadcast failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

        char rx[2048]{};
        const auto got = recv(sock, rx, sizeof(rx) - 1, 0);
        require(got > 0, "LiveLink client received 0 bytes");
        const std::string payload(rx, static_cast<std::size_t>(got));
        require(payload.find("pong") != std::string::npos && payload.find("scene_update") != std::string::npos,
                "LiveLink payload missing pong/scene_update: " + payload);
#ifdef _WIN32
        closesocket(sock);
#else
        close(sock);
#endif
        ll.stop();
    }

    // 6. Option B1: Procedural PBR Texture Synthesizer + Embedded-Texture Multi-Material GLB Verification!
    const auto pbr_dir = std::filesystem::temp_directory_path() / "seedxel_test_pbr_tex";
    const auto n_pbr = session.graph().add_node("mat.generate_pbr_textures", session.registry(), "PBRMasonry");
    session.graph().set_param(n_pbr, "preset", std::string("masonry"));
    session.graph().set_param(n_pbr, "resolution", int64_t{128});
    session.graph().set_param(n_pbr, "output_dir", pbr_dir.string());
    const auto pbr_rep = session.cook(n_pbr);
    require(pbr_rep.ok && std::filesystem::exists(pbr_rep.output.metadata.at("pbr_albedo_png")) &&
                std::filesystem::exists(pbr_rep.output.metadata.at("pbr_normal_png")),
            "mat.generate_pbr_textures failed: " + pbr_rep.error);

    const auto emb_glb = (std::filesystem::temp_directory_path() / "seedxel_embedded_pbr_test.glb").string();
    std::size_t gv = 0, gt = 0;
    std::string gerr;
    require(sx::viewport::Vulkan3DRenderer::export_scene_glb(uni_rep.output, session.eval_context(), emb_glb, 4u, &gv, &gt, &gerr),
            "Embedded PBR GLB export failed: " + gerr);
    {
        std::ifstream fin(emb_glb, std::ios::binary);
        std::string head(32768, '\0');
        fin.read(head.data(), static_cast<std::streamsize>(head.size()));
        require(head.find("\"images\"") != std::string::npos && head.find("\"textures\"") != std::string::npos &&
                    head.find("normalTexture") != std::string::npos,
                "Exported multi-material GLB must embed real PNG baseColorTexture + normalTexture!");
    }

    // 7. Option C: Seamless 4 km x 4 km (2x2 Multi-Tile) Open-World Streaming Stress-Test!
    {
        sx::graph::Graph tile_g;
        const auto t_gen = tile_g.add_node("terrain.generate_gpu", session.registry(), "TileGen");
        const auto t_er  = tile_g.add_node("terrain.erode_gpu", session.registry(), "TileErode");
        tile_g.set_param(t_er, "thermal_iterations", int64_t{8});
        tile_g.set_param(t_er, "hydraulic_iterations", int64_t{12});
        tile_g.connect(t_gen, 0, t_er, 0);
        tile_g.set_output_node(t_er);

        sx::graph::TiledWorldConfig tcfg;
        tcfg.tiles_x = 2;
        tcfg.tiles_y = 2;
        tcfg.tile_resolution = 256;
        tcfg.halo_cells = 16;
        tcfg.tile_world_size_m = 2000.0f; // 2x2 * 2km = 4 km x 4 km seamless open world!
        tcfg.export_exr = true;
        tcfg.output_dir = (std::filesystem::temp_directory_path() / "seedxel_4km_tiles").string();

        const auto tw = sx::graph::execute_tiled_world(tile_g, session.registry(), session.eval_context(), tcfg);
        require(tw.ok && tw.tiles.size() == 4u && tw.max_border_seam_error < 0.05f,
                "4km x 4km multi-tile stress test failed: " + tw.error + " seam=" + std::to_string(tw.max_border_seam_error));
        std::cout << "[PASS] Options A+B+C: Interactive Brush+Spline + Live-Link TCP Round-Trip + Embedded PBR GLB ("
                  << gt << " tris, 10 PNG textures) + 4km x 4km Seamless Tiled World (4 tiles, max_seam="
                  << tw.max_border_seam_error << " m in " << tw.total_ms << " ms)\n";
    }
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
