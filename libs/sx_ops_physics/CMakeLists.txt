add_library(sx_ops_physics STATIC
    src/destruction_ops.cpp
)
add_library(Seedxel::OpsPhysics ALIAS sx_ops_physics)

target_include_directories(sx_ops_physics PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_physics PUBLIC
    Seedxel::Graph
    Seedxel::Io
)

if(SEEDXEL_HAS_CYPHYS AND TARGET Cyphys::Runtime)
    target_link_libraries(sx_ops_physics PRIVATE Cyphys::Runtime CySkalyr::CySkalyr)
    target_compile_definitions(sx_ops_physics PUBLIC SEEDXEL_HAS_CYPHYS=1)
endif()

seedxel_apply_warnings(sx_ops_physics)
