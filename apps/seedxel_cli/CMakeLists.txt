add_executable(seedxel-cli
    src/main.cpp
)
if(MSVC)
    # Command-line arguments and file names in UTF-8.
    target_sources(seedxel-cli PRIVATE src/seedxel-cli.manifest)
endif()
target_link_libraries(seedxel-cli PRIVATE
    Seedxel::Mcp
)
set_target_properties(seedxel-cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_dependencies(seedxel-cli seedxel_shaders)
seedxel_apply_warnings(seedxel-cli)
