add_library(sx_graph STATIC
    src/graph.cpp
    src/builtin_ops.cpp
    src/digital_asset.cpp
    src/tiled_world.cpp
)
add_library(Seedxel::Graph ALIAS sx_graph)

target_include_directories(sx_graph PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_graph PUBLIC
    Seedxel::Core
    Seedxel::Gpu
    Seedxel::Io
    CyMCP::Core
)

if(Python_EXECUTABLE AND NOT SEEDXEL_PACKAGE_BUILD)
    target_compile_definitions(sx_graph PRIVATE SEEDXEL_PYTHON_EXE="${Python_EXECUTABLE}")
endif()

seedxel_apply_warnings(sx_graph)
