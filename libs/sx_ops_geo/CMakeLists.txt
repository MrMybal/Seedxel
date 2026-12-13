add_library(sx_ops_geo STATIC
    src/geo_ops.cpp
)
add_library(Seedxel::OpsGeo ALIAS sx_ops_geo)

target_include_directories(sx_ops_geo PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_geo PUBLIC
    Seedxel::Graph
)

seedxel_apply_warnings(sx_ops_geo)
