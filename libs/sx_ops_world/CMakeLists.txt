add_library(sx_ops_world STATIC
    src/road_ops.cpp
    src/road_junctions.hpp
    src/road_junctions.cpp
    src/foliage_ops.cpp
    src/foliage_sites.hpp
    src/foliage_sites.cpp
    src/forest_ops.cpp
    src/hydrology_biomes_ops.cpp
)
add_library(Seedxel::OpsWorld ALIAS sx_ops_world)

target_include_directories(sx_ops_world PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_world PUBLIC
    Seedxel::Graph
)

seedxel_apply_warnings(sx_ops_world)
