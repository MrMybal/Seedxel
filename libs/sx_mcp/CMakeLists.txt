add_library(sx_mcp STATIC
    src/session.cpp
    src/scene_data_tools.cpp
    src/live_link.cpp
)
add_library(Seedxel::Mcp ALIAS sx_mcp)

target_include_directories(sx_mcp PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_mcp PUBLIC
    Seedxel::Graph
    Seedxel::OpsWorld
    Seedxel::OpsCity
    Seedxel::OpsPhysics
    Seedxel::OpsGame
    Seedxel::OpsAi
    Seedxel::OpsSdf
    Seedxel::OpsGeo
    Seedxel::OpsSim
    Seedxel::Viewport
    CyMCP::Core
    CyMCP::MCP
)
if(WIN32)
    target_link_libraries(sx_mcp PUBLIC ws2_32)
endif()

seedxel_apply_warnings(sx_mcp)
