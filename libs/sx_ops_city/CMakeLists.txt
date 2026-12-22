add_library(sx_ops_city STATIC
    src/building_ops.cpp
    src/building_solver.cpp
    src/city_layout.cpp
    src/city_mesh_ops.cpp
    src/nav_ops.cpp
    src/micro_detail_ops.cpp
)
add_library(Seedxel::OpsCity ALIAS sx_ops_city)

target_include_directories(sx_ops_city PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_city PUBLIC
    Seedxel::Graph
)

if(SEEDXEL_HAS_CYVEKYR AND TARGET CyVekyr::Core)
    target_link_libraries(sx_ops_city PRIVATE CyVekyr::Core CySkalyr::CySkalyr)
    target_compile_definitions(sx_ops_city PUBLIC SEEDXEL_HAS_CYVEKYR=1)
endif()

seedxel_apply_warnings(sx_ops_city)
