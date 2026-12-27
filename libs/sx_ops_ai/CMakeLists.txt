add_library(sx_ops_ai STATIC
    src/ai_ops.cpp
    src/python_worker.cpp
)
add_library(Seedxel::OpsAi ALIAS sx_ops_ai)

target_include_directories(sx_ops_ai PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_ai PUBLIC
    Seedxel::Graph
)
# Worker scripts of a development tree; an installed package uses the copies it ships.
if(NOT SEEDXEL_PACKAGE_BUILD)
    target_compile_definitions(sx_ops_ai PRIVATE
        SEEDXEL_DEV_SCRIPT_DIR="${PROJECT_SOURCE_DIR}/scripts/genai_bridge"
    )
endif()
if(WIN32)
    target_link_libraries(sx_ops_ai PRIVATE advapi32)
endif()

if(SEEDXEL_HAS_CYNNL AND TARGET cynnl_core)
    target_link_libraries(sx_ops_ai PRIVATE cynnl_core)
    target_compile_definitions(sx_ops_ai PUBLIC SEEDXEL_HAS_CYNNL=1)
endif()

seedxel_apply_warnings(sx_ops_ai)
