add_executable(seedxel-studio
    src/main.cpp
    src/installation.cpp
    src/scene_job.cpp
)
if(WIN32)
    # UTF-8 as the process code page: the narrow Windows calls of the libraries accept every file name.
    target_sources(seedxel-studio PRIVATE seedxel-studio.manifest)
endif()
target_link_libraries(seedxel-studio PRIVATE
    Seedxel::Mcp
    CyUI::Core
    CyUI::Nodes
    CyUI::CodeEditor
    CyUI::Plots
    CyUI::DataGrid
    CyUI::FilePicker
    CyUI::Terminal
    SDL3::SDL3
    ${SEEDXEL_VOLK_TARGET}
)
set_target_properties(seedxel-studio PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_custom_target(seedxel_manual
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${PROJECT_SOURCE_DIR}/Documentation" "${CMAKE_BINARY_DIR}/Documentation"
    VERBATIM
)
add_dependencies(seedxel-studio seedxel_shaders seedxel_manual)
seedxel_apply_warnings(seedxel-studio)
