add_library(sx_core STATIC
    src/hash.cpp
    src/runtime.cpp
    src/geometry.cpp
    src/world.cpp
    src/city.cpp
    src/image_io.cpp
)
add_library(Seedxel::Core ALIAS sx_core)

target_include_directories(sx_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sx_core PRIVATE seedxel_stb ${CMAKE_DL_LIBS})

if(SEEDXEL_WITH_CYSKALYR AND EXISTS "${SEEDXEL_CYSKALYR_DIR}")
    target_include_directories(sx_core PUBLIC "${SEEDXEL_CYSKALYR_DIR}/include")
    target_compile_definitions(sx_core PUBLIC SEEDXEL_HAS_CYSKALYR=1)
endif()

seedxel_apply_warnings(sx_core)
