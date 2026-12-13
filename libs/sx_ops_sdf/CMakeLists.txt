add_library(sx_ops_sdf STATIC
    src/sdf_ops.cpp
)
add_library(Seedxel::OpsSdf ALIAS sx_ops_sdf)

target_include_directories(sx_ops_sdf PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_sdf PUBLIC
    Seedxel::Graph
)

seedxel_apply_warnings(sx_ops_sdf)
