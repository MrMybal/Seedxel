add_executable(seedxel-cli
    src/main.cpp
)
target_link_libraries(seedxel-cli PRIVATE
    Seedxel::Mcp
)
set_target_properties(seedxel-cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_dependencies(seedxel-cli seedxel_shaders)
seedxel_apply_warnings(seedxel-cli)
