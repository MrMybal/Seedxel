add_library(sx_viewport STATIC
    src/renderer_3d.cpp
)
add_library(Seedxel::Viewport ALIAS sx_viewport)

target_include_directories(sx_viewport PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_viewport PUBLIC
    Seedxel::Graph
)

seedxel_apply_warnings(sx_viewport)
