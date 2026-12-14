add_library(sx_viewport STATIC
    src/renderer_3d.cpp
    src/cyveyl_backend.cpp
)
add_library(Seedxel::Viewport ALIAS sx_viewport)

target_include_directories(sx_viewport PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_viewport PUBLIC
    Seedxel::Graph
)

if(SEEDXEL_HAS_CYVEYL AND TARGET Cyveyl::Cyveyl AND TARGET Cyprisme::Cook)
    target_link_libraries(sx_viewport PRIVATE
        Cyveyl::Cyveyl
        Cyprisme::Cook
        Cyprisme::Runtime
        CySkalyr::CySkalyr
    )
    target_compile_definitions(sx_viewport PUBLIC SEEDXEL_HAS_CYVEYL=1)
    target_compile_definitions(sx_viewport PRIVATE
        SEEDXEL_CYVEYL_SHADERS_DIR="${Cyveyl_SHADERS_DIR}"
        SEEDXEL_CYVEYL_SPIRV_DIR="${Cyveyl_SPIRV_DIR}"
        SEEDXEL_CYPRISME_SHADERS_DIR="${Cyprisme_SHADERS_DIR}"
        SEEDXEL_CYPRISME_SHARED_HEADERS_DIR="${Cyprisme_SHARED_HEADERS_DIR}"
    )
endif()

seedxel_apply_warnings(sx_viewport)
