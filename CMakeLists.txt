cmake_minimum_required(VERSION 3.24)

set(SEEDXEL_VERSION "0.1.0" CACHE STRING "Seedxel version")
project(Seedxel VERSION "${SEEDXEL_VERSION}" LANGUAGES C CXX)

if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    include(cmake/MsvcNinjaDependencies.cmake)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)
include(CTest)

# --- Build options ---
option(SEEDXEL_BUILD_CLI "Build headless AI-first CLI (seedxel-cli)" ON)
option(SEEDXEL_BUILD_STUDIO "Build desktop editor (SDL3 + Vulkan + CyUI)" ON)
option(SEEDXEL_BUILD_PYTHON "Build Python extension module via nanobind" ON)
option(SEEDXEL_BUILD_TESTS "Build Seedxel automated tests" ON)
option(SEEDXEL_PACKAGE_BUILD "Use relocatable resource paths for CyInstaller" OFF)
option(SEEDXEL_ENABLE_HTTP_MCP "Enable CyMCPSDK HTTP/AI/Local modules when libcurl is available" ON)

# --- Optional read-only adapters for MrMybal's game-engine libraries (auto-detected if present) ---
option(SEEDXEL_WITH_CYSKALYR "Enable read-only CySkalyr SIMD math adapter" ON)
option(SEEDXEL_WITH_CYPHYS "Enable read-only Cyphys physics & destruction adapter" ON)
option(SEEDXEL_WITH_CYPRISM "Enable read-only Cyprism meshlet adapter" ON)
option(SEEDXEL_WITH_CYVEYL "Enable read-only Cyveyl 2.4.0 AAA Vulkan/OpenPBR/PathTracing renderer backend" ON)
option(SEEDXEL_WITH_CYVEKYR "Enable read-only CyVekyr navigation adapter" ON)
option(SEEDXEL_WITH_CYKINE "Enable read-only CyKine skeletal animation adapter" ON)
option(SEEDXEL_WITH_CYNNL "Enable read-only CyNNL neural training & inference adapter" ON)
option(SEEDXEL_WITH_CYNSD "Enable read-only CyNSD neural skinning adapter" ON)
option(SEEDXEL_WITH_CYNCH "Enable read-only CyNCH neural cloth/hair adapter" ON)
option(SEEDXEL_WITH_CYNFS "Enable read-only CyNFS neural fluid adapter" ON)
option(SEEDXEL_WITH_CYNSB "Enable read-only CyNSB neural soft-body adapter" ON)

set(SEEDXEL_CYNGINE_ROOT "" CACHE PATH "Optional local root folder holding CySokl/CySkalyr/Cyphys/Cyprism/CyVekyr/CyKine/CyNNL (read-only)")
set(SEEDXEL_CYSKALYR_DIR "" CACHE PATH "Optional local path to CySkalyr (read-only)")
set(SEEDXEL_CYNNL_DIR "" CACHE PATH "Optional local path to CyNNL (read-only)")
set(SEEDXEL_SLANG_DIR "" CACHE PATH "Optional local Slang directory containing bin/slangc")

# CMake's RelWithDebInfo flags for MSVC (/O2 /Ob1) only inline functions marked inline.
if(MSVC)
    foreach(_lang IN ITEMS C CXX)
        string(REPLACE "/Ob1" "/Ob2" CMAKE_${_lang}_FLAGS_RELWITHDEBINFO "${CMAKE_${_lang}_FLAGS_RELWITHDEBINFO}")
    endforeach()
endif()

function(seedxel_apply_warnings target)
    target_compile_features(${target} PUBLIC cxx_std_20)
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

if(SEEDXEL_BUILD_PYTHON AND UNIX)
    # Static dependencies such as CyNNL also end up in the Python extension.
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
include(cmake/SeedxelDeps.cmake)
include(cmake/SlangTools.cmake)

if(SEEDXEL_PACKAGE_BUILD AND MSVC)
    add_link_options("/PDBALTPATH:%_PDB%")
endif()

# --- Core libraries ---
add_subdirectory(libs/sx_core)
add_subdirectory(libs/sx_gpu)
add_subdirectory(libs/sx_io)
add_subdirectory(libs/sx_graph)
add_subdirectory(libs/sx_ops_world)
add_subdirectory(libs/sx_ops_city)
add_subdirectory(libs/sx_ops_physics)
add_subdirectory(libs/sx_ops_game)
add_subdirectory(libs/sx_ops_ai)
add_subdirectory(libs/sx_ops_sdf)
add_subdirectory(libs/sx_ops_geo)
add_subdirectory(libs/sx_ops_sim)
add_subdirectory(libs/sx_viewport)
add_subdirectory(libs/sx_mcp)

if(SEEDXEL_BUILD_PYTHON)
    add_subdirectory(libs/sx_python)
endif()

# --- Shaders ---
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/terrain_height.slang"
    ENTRY computeMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/terrain_height.comp.spv"
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/terrain_thermal_erosion.slang"
    ENTRY computeMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/terrain_thermal_erosion.comp.spv"
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/terrain_hydraulic_erosion.slang"
    ENTRY computeMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/terrain_hydraulic_erosion.comp.spv"
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/terrain_masks.slang"
    ENTRY computeMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/terrain_masks.comp.spv"
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/heightfield_preview.slang"
    ENTRY computeMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/heightfield_preview.comp.spv"
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/sky_dome.slang"
    ENTRY vertexMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/sky_dome.vert.spv"
    EXTRA_ARGS -matrix-layout-column-major
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/sky_dome.slang"
    ENTRY fragmentMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/sky_dome.frag.spv"
    EXTRA_ARGS -matrix-layout-column-major
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/viewport_3d.slang"
    ENTRY vertexMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/viewport_3d.vert.spv"
    EXTRA_ARGS -matrix-layout-column-major
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/viewport_3d.slang"
    ENTRY vertexInstancedMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/viewport_3d_instanced.vert.spv"
    EXTRA_ARGS -matrix-layout-column-major
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/viewport_3d.slang"
    ENTRY fragmentMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/viewport_3d.frag.spv"
    EXTRA_ARGS -matrix-layout-column-major
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/shadow_depth.slang"
    ENTRY vertexMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/shadow_depth.vert.spv"
    EXTRA_ARGS -matrix-layout-column-major
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/shadow_depth.slang"
    ENTRY vertexInstancedMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/shadow_depth_instanced.vert.spv"
    EXTRA_ARGS -matrix-layout-column-major
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/instance_cull.slang"
    ENTRY computeMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/instance_cull.comp.spv"
)
seedxel_add_slang_shader(
    TARGET seedxel_shaders
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/bloom_post.slang"
    ENTRY computeMain
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/bloom_post.comp.spv"
)

# --- Applications ---
if(SEEDXEL_BUILD_CLI)
    add_subdirectory(apps/seedxel_cli)
endif()

if(SEEDXEL_BUILD_STUDIO)
    add_subdirectory(apps/seedxel_studio)
endif()

if(TARGET seedxel-cli AND TARGET seedxel-studio)
    include(cmake/SeedxelInstall.cmake)
endif()

# --- Tests ---
if(SEEDXEL_BUILD_TESTS AND BUILD_TESTING)
    add_subdirectory(tests)
endif()
