if(NOT SEEDXEL_HAS_PYTHON)
    return()
endif()

nanobind_add_module(seedxel_py
    src/module.cpp
)
set_target_properties(seedxel_py PROPERTIES
    OUTPUT_NAME "seedxel"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
)
target_link_libraries(seedxel_py PRIVATE Seedxel::Mcp)
seedxel_apply_warnings(seedxel_py)
