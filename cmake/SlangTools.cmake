# Locates or downloads the official Slang toolchain (slangc + runtime headers/libs) for Windows & Linux.

set(_slang_hints
    "${SEEDXEL_SLANG_DIR}/bin"
    "$ENV{SLANG_ROOT}/bin"
    "${PROJECT_SOURCE_DIR}/../Shaderixel/external/slang/bin"
    "$ENV{VULKAN_SDK}/Bin"
    "$ENV{VULKAN_SDK}/bin"
)

find_program(SLANGC_EXECUTABLE NAMES slangc HINTS ${_slang_hints})

if(NOT SLANGC_EXECUTABLE)
    set(SEEDXEL_SLANG_RELEASE_VERSION "2025.6.3" CACHE STRING "Slang release version to download if slangc is absent")
    if(WIN32)
        set(_slang_url "https://github.com/shader-slang/slang/releases/download/v${SEEDXEL_SLANG_RELEASE_VERSION}/slang-${SEEDXEL_SLANG_RELEASE_VERSION}-windows-x86_64.zip")
    elseif(UNIX AND NOT APPLE)
        set(_slang_url "https://github.com/shader-slang/slang/releases/download/v${SEEDXEL_SLANG_RELEASE_VERSION}/slang-${SEEDXEL_SLANG_RELEASE_VERSION}-linux-x86_64.tar.gz")
    endif()

    if(_slang_url)
        message(STATUS "Seedxel: slangc not found locally -> downloading prebuilt Slang ${SEEDXEL_SLANG_RELEASE_VERSION}")
        FetchContent_Declare(slang_prebuilt
            URL "${_slang_url}"
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(slang_prebuilt)
        find_program(SLANGC_EXECUTABLE NAMES slangc
            HINTS "${slang_prebuilt_SOURCE_DIR}/bin"
            NO_DEFAULT_PATH
        )
        set(SEEDXEL_SLANG_ROOT "${slang_prebuilt_SOURCE_DIR}" CACHE PATH "Resolved Slang root directory" FORCE)
    endif()
else()
    get_filename_component(_slang_bin_dir "${SLANGC_EXECUTABLE}" DIRECTORY)
    get_filename_component(_slang_root_dir "${_slang_bin_dir}" DIRECTORY)
    set(SEEDXEL_SLANG_ROOT "${_slang_root_dir}" CACHE PATH "Resolved Slang root directory" FORCE)
endif()

if(SLANGC_EXECUTABLE)
    message(STATUS "Seedxel: Using slangc at ${SLANGC_EXECUTABLE}")
else()
    message(FATAL_ERROR "Seedxel requires Slang (slangc). Set SEEDXEL_SLANG_DIR or install Slang.")
endif()

function(seedxel_add_slang_shader)
    cmake_parse_arguments(ARG "" "TARGET;SOURCE;ENTRY;OUTPUT;PROFILE" "EXTRA_ARGS" ${ARGN})
    if(NOT ARG_PROFILE)
        set(ARG_PROFILE "spirv_1_5")
    endif()
    get_filename_component(_out_dir "${ARG_OUTPUT}" DIRECTORY)
    add_custom_command(
        OUTPUT "${ARG_OUTPUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_out_dir}"
        COMMAND "${SLANGC_EXECUTABLE}" "${ARG_SOURCE}"
            -target spirv
            -profile ${ARG_PROFILE}
            -entry ${ARG_ENTRY}
            -fvk-use-entrypoint-name
            ${ARG_EXTRA_ARGS}
            -o "${ARG_OUTPUT}"
        DEPENDS "${ARG_SOURCE}"
        COMMENT "Compiling Slang shader ${ARG_SOURCE} -> ${ARG_OUTPUT}"
        VERBATIM
    )
    if(NOT TARGET ${ARG_TARGET})
        add_custom_target(${ARG_TARGET} ALL)
    endif()
    string(MAKE_C_IDENTIFIER "${ARG_OUTPUT}" _step_id)
    add_custom_target(${ARG_TARGET}_${_step_id} DEPENDS "${ARG_OUTPUT}")
    add_dependencies(${ARG_TARGET} ${ARG_TARGET}_${_step_id})
endfunction()
