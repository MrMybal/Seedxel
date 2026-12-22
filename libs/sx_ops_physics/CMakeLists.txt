add_library(sx_ops_physics STATIC
    src/aftermath_ops.cpp
    src/destruction_ops.cpp
    src/destruction_sim.cpp
    src/fracture_assembly.cpp
    src/fracture_core.cpp
    src/mesh_cut.cpp
    src/rigid_world.cpp
)
add_library(Seedxel::OpsPhysics ALIAS sx_ops_physics)

target_include_directories(sx_ops_physics PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_physics PUBLIC
    Seedxel::Graph
    Seedxel::Io
    Seedxel::OpsSim
)

if(SEEDXEL_HAS_CYPHYS AND TARGET Cyphys::Runtime)
    target_link_libraries(sx_ops_physics PRIVATE Cyphys::Runtime CySkalyr::CySkalyr)
    target_compile_definitions(sx_ops_physics PUBLIC SEEDXEL_HAS_CYPHYS=1)
endif()

seedxel_apply_warnings(sx_ops_physics)
