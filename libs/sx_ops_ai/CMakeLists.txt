add_library(sx_ops_ai STATIC
    src/ai_ops.cpp
)
add_library(Seedxel::OpsAi ALIAS sx_ops_ai)

target_include_directories(sx_ops_ai PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_ops_ai PUBLIC
    Seedxel::Graph
    PRIVATE CyMCP::Platform
)

if(SEEDXEL_HAS_CYNNL AND TARGET cynnl_core)
    target_link_libraries(sx_ops_ai PRIVATE cynnl_core)
    target_compile_definitions(sx_ops_ai PUBLIC SEEDXEL_HAS_CYNNL=1)
endif()
if(SEEDXEL_WITH_CYNFS)
    target_compile_definitions(sx_ops_ai PUBLIC SEEDXEL_HAS_CYNFS=1)
endif()
if(SEEDXEL_WITH_CYNCH)
    target_compile_definitions(sx_ops_ai PUBLIC SEEDXEL_HAS_CYNCH=1)
endif()
if(SEEDXEL_WITH_CYNSB)
    target_compile_definitions(sx_ops_ai PUBLIC SEEDXEL_HAS_CYNSB=1)
endif()
if(SEEDXEL_WITH_CYNSD)
    target_compile_definitions(sx_ops_ai PUBLIC SEEDXEL_HAS_CYNSD=1)
endif()
if(SEEDXEL_WITH_CYKINE)
    target_compile_definitions(sx_ops_ai PUBLIC SEEDXEL_HAS_CYKINE=1)
endif()

seedxel_apply_warnings(sx_ops_ai)
