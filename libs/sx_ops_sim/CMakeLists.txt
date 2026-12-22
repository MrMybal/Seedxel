add_library(sx_ops_sim STATIC
    src/sim_ops.cpp
    src/humanoid.cpp
    src/smoke_volume.cpp
    src/surface_nets.cpp
)
add_library(Seedxel::OpsSim ALIAS sx_ops_sim)

target_include_directories(sx_ops_sim PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_sim PUBLIC
    Seedxel::Graph
)

if(SEEDXEL_HAS_CYKINE AND TARGET CyKine::Core)
    target_link_libraries(sx_ops_sim PRIVATE CyKine::Core CySkalyr::CySkalyr)
    target_compile_definitions(sx_ops_sim PUBLIC SEEDXEL_HAS_CYKINE=1)
endif()
if(SEEDXEL_HAS_CYNSD AND TARGET seedxel_cynsd_core)
    target_link_libraries(sx_ops_sim PRIVATE seedxel_cynsd_core)
    target_compile_definitions(sx_ops_sim PUBLIC SEEDXEL_HAS_CYNSD=1)
endif()
if(SEEDXEL_HAS_CYNCH AND TARGET seedxel_cynch_core)
    target_link_libraries(sx_ops_sim PRIVATE seedxel_cynch_core)
    target_compile_definitions(sx_ops_sim PUBLIC SEEDXEL_HAS_CYNCH=1)
endif()
if(SEEDXEL_HAS_CYNFS AND TARGET seedxel_cynfs_core)
    target_link_libraries(sx_ops_sim PRIVATE seedxel_cynfs_core)
    target_compile_definitions(sx_ops_sim PUBLIC SEEDXEL_HAS_CYNFS=1)
endif()
if(SEEDXEL_HAS_CYNSB AND TARGET seedxel_cynsb_core)
    target_link_libraries(sx_ops_sim PRIVATE seedxel_cynsb_core)
    target_compile_definitions(sx_ops_sim PUBLIC SEEDXEL_HAS_CYNSB=1)
endif()

seedxel_apply_warnings(sx_ops_sim)
