add_library(sx_tinyexr_miniz STATIC
    "${tinyexr_SOURCE_DIR}/deps/miniz/miniz.c"
)
target_include_directories(sx_tinyexr_miniz PUBLIC "${tinyexr_SOURCE_DIR}/deps/miniz")
set_target_properties(sx_tinyexr_miniz PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(sx_io STATIC
    src/mesh_util.cpp
    src/exr_io.cpp
    src/glb_io.cpp
    src/obj_io.cpp
    src/fbx_io.cpp
    src/usda_io.cpp
    src/blend_io.cpp
    src/uasset_io.cpp
    src/destruction_io.cpp
    src/universal_mesh_io.cpp
    src/modular_kit_io.cpp
    src/file_watcher.cpp
)
add_library(Seedxel::Io ALIAS sx_io)
target_compile_definitions(sx_io PRIVATE SEEDXEL_VERSION="${SEEDXEL_VERSION}")

target_include_directories(sx_io PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(sx_io SYSTEM PRIVATE
    "${tinyexr_SOURCE_DIR}"
)
target_link_libraries(sx_io PUBLIC
    Seedxel::Core
    CyMCP::Core
)
target_link_libraries(sx_io PRIVATE
    sx_tinyexr_miniz
)
if(SEEDXEL_HAS_UFBX AND TARGET seedxel_ufbx)
    target_link_libraries(sx_io PRIVATE seedxel_ufbx)
    target_compile_definitions(sx_io PRIVATE SEEDXEL_HAS_UFBX=1)
endif()

seedxel_apply_warnings(sx_io)
