add_executable(seedxel_phase0_tests
    test_phase0.cpp
)
target_link_libraries(seedxel_phase0_tests PRIVATE
    Seedxel::Mcp
)
add_dependencies(seedxel_phase0_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase0_tests)
add_test(NAME seedxel_phase0_tests COMMAND seedxel_phase0_tests)

add_executable(seedxel_phase1_tests
    test_phase1.cpp
)
target_link_libraries(seedxel_phase1_tests PRIVATE
    Seedxel::Mcp
)
add_dependencies(seedxel_phase1_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase1_tests)
add_test(NAME seedxel_phase1_tests COMMAND seedxel_phase1_tests)

add_executable(seedxel_phase2_tests
    test_phase2.cpp
)
target_link_libraries(seedxel_phase2_tests PRIVATE
    Seedxel::Mcp
)
add_dependencies(seedxel_phase2_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase2_tests)
add_test(NAME seedxel_phase2_tests COMMAND seedxel_phase2_tests)

add_executable(seedxel_phase3_tests
    test_phase3.cpp
)
target_link_libraries(seedxel_phase3_tests PRIVATE
    Seedxel::Mcp
)
add_dependencies(seedxel_phase3_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase3_tests)
add_test(NAME seedxel_phase3_tests COMMAND seedxel_phase3_tests)

add_executable(seedxel_phase4_tests
    test_phase4.cpp
)
target_link_libraries(seedxel_phase4_tests PRIVATE
    Seedxel::Mcp
)
target_compile_definitions(seedxel_phase4_tests PRIVATE
    SEEDXEL_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)
add_dependencies(seedxel_phase4_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase4_tests)
add_test(NAME seedxel_phase4_tests COMMAND seedxel_phase4_tests)

add_executable(seedxel_phase5_tests
    test_phase5.cpp
)
target_link_libraries(seedxel_phase5_tests PRIVATE
    Seedxel::Mcp
)
target_compile_definitions(seedxel_phase5_tests PRIVATE
    SEEDXEL_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    SEEDXEL_PYTHON_EXE="${Python_EXECUTABLE}"
)
add_dependencies(seedxel_phase5_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase5_tests)
add_test(NAME seedxel_phase5_tests COMMAND seedxel_phase5_tests)

add_executable(seedxel_phase6_tests
    test_phase6.cpp
)
target_link_libraries(seedxel_phase6_tests PRIVATE
    Seedxel::Mcp
)
add_dependencies(seedxel_phase6_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase6_tests)
add_test(NAME seedxel_phase6_tests COMMAND seedxel_phase6_tests)

add_executable(seedxel_phase7_tests
    test_phase7.cpp
)
target_link_libraries(seedxel_phase7_tests PRIVATE
    Seedxel::Mcp
)
add_dependencies(seedxel_phase7_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase7_tests)
add_test(NAME seedxel_phase7_tests COMMAND seedxel_phase7_tests)

add_executable(seedxel_phase8_tests
    test_phase8.cpp
)
target_link_libraries(seedxel_phase8_tests PRIVATE
    Seedxel::Mcp
)
add_dependencies(seedxel_phase8_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase8_tests)
add_test(NAME seedxel_phase8_tests COMMAND seedxel_phase8_tests)

add_executable(seedxel_phase9_tests
    test_phase9.cpp
)
target_link_libraries(seedxel_phase9_tests PRIVATE
    Seedxel::Mcp
)
add_dependencies(seedxel_phase9_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase9_tests)
add_test(NAME seedxel_phase9_tests COMMAND seedxel_phase9_tests)

add_executable(seedxel_phase10_tests
    test_phase10.cpp
)
target_link_libraries(seedxel_phase10_tests PRIVATE
    Seedxel::Mcp
)
add_dependencies(seedxel_phase10_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase10_tests)
add_test(NAME seedxel_phase10_tests COMMAND seedxel_phase10_tests)

add_executable(seedxel_phase11_14_tests
    test_phase11_14.cpp
)
target_link_libraries(seedxel_phase11_14_tests PRIVATE
    Seedxel::Mcp
)
target_compile_definitions(seedxel_phase11_14_tests PRIVATE
    SEEDXEL_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)
add_dependencies(seedxel_phase11_14_tests seedxel_shaders)
seedxel_apply_warnings(seedxel_phase11_14_tests)
add_test(NAME seedxel_phase11_14_tests COMMAND seedxel_phase11_14_tests)

# One executable per module.
foreach(module IN ITEMS core viewport io city world sim destruction)
    set(target seedxel_${module}_tests)
    add_executable(${target} test_${module}.cpp)
    target_link_libraries(${target} PRIVATE Seedxel::Mcp)
    target_compile_definitions(${target} PRIVATE
        SEEDXEL_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        SEEDXEL_PYTHON_EXE="${Python_EXECUTABLE}"
    )
    add_dependencies(${target} seedxel_shaders)
    seedxel_apply_warnings(${target})
    add_test(NAME ${target} COMMAND ${target})
endforeach()

if(TARGET seedxel-cli)
    if(NOT Python_EXECUTABLE)
        find_package(Python 3.10 COMPONENTS Interpreter QUIET)
    endif()
    if(Python_EXECUTABLE)
        set(agent_test_args "$<TARGET_FILE:seedxel-cli>")
        if(TARGET seedxel_py)
            list(APPEND agent_test_args "$<TARGET_FILE_DIR:seedxel_py>")
        endif()
        add_test(NAME seedxel_agent_interfaces
            COMMAND "${Python_EXECUTABLE}" -u "${CMAKE_CURRENT_SOURCE_DIR}/test_agent_interfaces.py" ${agent_test_args})
        set_tests_properties(seedxel_agent_interfaces PROPERTIES TIMEOUT 300)
    endif()
endif()
