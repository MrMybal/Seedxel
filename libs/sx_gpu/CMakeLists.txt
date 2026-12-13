add_library(sx_gpu STATIC
    src/slang_compiler.cpp
    src/vulkan_context.cpp
)
add_library(Seedxel::Gpu ALIAS sx_gpu)

target_include_directories(sx_gpu PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_gpu PUBLIC
    Seedxel::Core
    volk::volk
    seedxel_vma
)
target_compile_definitions(sx_gpu PRIVATE
    SEEDXEL_DEFAULT_SLANGC_PATH="${SLANGC_EXECUTABLE}"
    SEEDXEL_DEFAULT_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders"
)

seedxel_apply_warnings(sx_gpu)
