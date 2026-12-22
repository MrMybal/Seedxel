add_library(sx_ops_game STATIC
    src/game_ops.cpp
    src/json_file.cpp
)
add_library(Seedxel::OpsGame ALIAS sx_ops_game)

target_include_directories(sx_ops_game PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_game PUBLIC
    Seedxel::Graph
)

if(SEEDXEL_HAS_CYPRISM AND TARGET Cyprisme::Cook)
    target_link_libraries(sx_ops_game PRIVATE Cyprisme::Cook Cyprisme::Runtime CySkalyr::CySkalyr)
    target_compile_definitions(sx_ops_game PUBLIC SEEDXEL_HAS_CYPRISM=1)
endif()

seedxel_apply_warnings(sx_ops_game)
