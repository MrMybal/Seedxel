# Dependency helper matching the FETCHCONTENT_SOURCE_DIR_* workflow across CyUI / CyMCPSDK / MeshShade.

function(seedxel_fetch_source name repository revision)
    string(TOUPPER "${name}" upper)
    set(default "")
    foreach(candidate ${ARGN})
        if(NOT default AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${candidate}")
            get_filename_component(default "${CMAKE_CURRENT_SOURCE_DIR}/${candidate}" ABSOLUTE)
        endif()
    endforeach()
    set("FETCHCONTENT_SOURCE_DIR_${upper}" "${default}" CACHE PATH "Local ${name} sources (read-only)")
    FetchContent_Declare(${name}
        URL "https://github.com/${repository}/archive/${revision}.tar.gz"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SOURCE_SUBDIR "_seedxel_no_auto_subdir"
    )
    FetchContent_MakeAvailable(${name})
    set("${name}_SOURCE_DIR" "${${name}_SOURCE_DIR}" PARENT_SCOPE)
endfunction()

# --- Core dependencies ---
seedxel_fetch_source(cymcpsdk MrMybal/CyMCPSDK 721df76c33e49d7d7b05bb55dc388e2b2207184b ../CyMCPSDK)
seedxel_fetch_source(vulkan_headers KhronosGroup/Vulkan-Headers b26454f3ccd67e704117a39295fa13935fd3804c ../Cyngine/third_party/_deps/vulkan_headers)
seedxel_fetch_source(volk zeux/volk b8f91c03139cbfc8bc3803d4c40d099c33f9d3f7 ../Cyngine/third_party/_deps/volk)
seedxel_fetch_source(vma GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator v3.2.1 ../Cyngine/third_party/_deps/vma)
seedxel_fetch_source(stb nothings/stb 9600522de53973336fa033a289858a4354cbb04c ../Cyngine/third_party/_deps/stb)
seedxel_fetch_source(tinyexr syoyo/tinyexr v1.0.9)

# --- Optional read-only _Cyngine pre-installed packages (CySokl, CySkalyr, Cyprisme, Cyveyl, Cyphys, CyVekyr, CyKine) ---
# Discovered early so when Cyveyl::Rhi is enabled, it acts as the single ODR provider for volk + VMA!
set(_sx_cyngine_root "${SEEDXEL_CYNGINE_ROOT}")
if(NOT _sx_cyngine_root AND EXISTS "${PROJECT_SOURCE_DIR}/../_Cyngine")
    get_filename_component(_sx_cyngine_root "${PROJECT_SOURCE_DIR}/../_Cyngine" ABSOLUTE)
endif()

if(_sx_cyngine_root)
    set(_sx_inst_sub "build/install")
    if(UNIX AND NOT APPLE)
        set(_sx_inst_sub "build/install-linux")
    endif()
    foreach(_cylib IN ITEMS CySokl CySkalyr Cyprism Cyveyl Cyphys CyVekyr CyKine)
        if(EXISTS "${_sx_cyngine_root}/${_cylib}/${_sx_inst_sub}")
            list(APPEND CMAKE_PREFIX_PATH "${_sx_cyngine_root}/${_cylib}/${_sx_inst_sub}")
        elseif(UNIX AND NOT APPLE)
            # A shared Windows/WSL checkout may contain only MSVC libraries.
            set(_fallback "${_sx_cyngine_root}/${_cylib}/build/install")
            file(GLOB _msvc_libs "${_fallback}/lib/*.lib")
            if(IS_DIRECTORY "${_fallback}" AND NOT _msvc_libs)
                list(APPEND CMAKE_PREFIX_PATH "${_fallback}")
            endif()
        endif()
    endforeach()
endif()

set(SEEDXEL_HAS_CYSKALYR FALSE)
set(SEEDXEL_HAS_CYPRISM FALSE)
set(SEEDXEL_HAS_CYVEYL FALSE)
set(SEEDXEL_HAS_CYPHYS FALSE)
set(SEEDXEL_HAS_CYVEKYR FALSE)
set(SEEDXEL_HAS_CYKINE FALSE)

if(SEEDXEL_WITH_CYSKALYR OR SEEDXEL_WITH_CYPRISM OR SEEDXEL_WITH_CYVEYL OR SEEDXEL_WITH_CYPHYS OR SEEDXEL_WITH_CYVEKYR OR SEEDXEL_WITH_CYKINE)
    find_package(CySokl CONFIG QUIET)
    find_package(CySkalyr CONFIG QUIET)
    if(TARGET CySkalyr::CySkalyr)
        set(SEEDXEL_HAS_CYSKALYR TRUE)
        message(STATUS "Seedxel: Read-only CySkalyr SIMD math adapter ENABLED")
    endif()
endif()
if((SEEDXEL_WITH_CYPRISM OR SEEDXEL_WITH_CYVEYL) AND SEEDXEL_HAS_CYSKALYR)
    find_package(Cyprisme CONFIG QUIET)
    if(TARGET Cyprisme::Cook)
        set_target_properties(Cyprisme::Cook PROPERTIES MAP_IMPORTED_CONFIG_RELWITHDEBINFO RELEASE)
        if(TARGET Cyprisme::Runtime)
            set_target_properties(Cyprisme::Runtime PROPERTIES MAP_IMPORTED_CONFIG_RELWITHDEBINFO RELEASE)
        endif()
        set(SEEDXEL_HAS_CYPRISM TRUE)
        message(STATUS "Seedxel: Read-only Cyprisme meshlet adapter ENABLED")
    endif()
endif()
if(SEEDXEL_WITH_CYVEYL AND SEEDXEL_HAS_CYPRISM)
    find_package(Cyveyl CONFIG QUIET)
    if(TARGET Cyveyl::Cyveyl AND TARGET Cyveyl::Rhi)
        foreach(_cyv_t IN ITEMS Cyveyl::Rhi Cyveyl::RenderGraph Cyveyl::Core Cyveyl::Gltf)
            if(TARGET ${_cyv_t})
                set_target_properties(${_cyv_t} PROPERTIES MAP_IMPORTED_CONFIG_RELWITHDEBINFO RELEASE)
            endif()
        endforeach()
        set(SEEDXEL_HAS_CYVEYL TRUE)
        message(STATUS "Seedxel: Read-only Cyveyl ${Cyveyl_VERSION} AAA Vulkan/OpenPBR/PathTracing renderer ENABLED (SPIRV=${Cyveyl_HAS_SPIRV})")
    endif()
endif()
if(SEEDXEL_WITH_CYPHYS AND SEEDXEL_HAS_CYSKALYR)
    find_package(Cyphys CONFIG QUIET)
    if(TARGET Cyphys::Runtime)
        set(SEEDXEL_HAS_CYPHYS TRUE)
        message(STATUS "Seedxel: Read-only Cyphys 3D physics & destruction adapter ENABLED")
    endif()
endif()
if(SEEDXEL_WITH_CYVEKYR AND SEEDXEL_HAS_CYSKALYR)
    find_package(CyVekyr CONFIG QUIET)
    if(TARGET CyVekyr::Core)
        set(SEEDXEL_HAS_CYVEKYR TRUE)
        message(STATUS "Seedxel: Read-only CyVekyr navigation & ZoneGraph adapter ENABLED")
    endif()
endif()
if(SEEDXEL_WITH_CYKINE AND SEEDXEL_HAS_CYSKALYR)
    find_package(CyKine CONFIG QUIET)
    if(TARGET CyKine::Core)
        set_target_properties(CyKine::Core PROPERTIES MAP_IMPORTED_CONFIG_RELWITHDEBINFO RELEASE)
        set(SEEDXEL_HAS_CYKINE TRUE)
        message(STATUS "Seedxel: Read-only CyKine skeletal animation adapter ENABLED")
    endif()
endif()

# --- Vulkan headers + volk + VMA ---
set(VULKAN_HEADERS_INSTALL_DIR "${vulkan_headers_SOURCE_DIR}" CACHE PATH "" FORCE)
add_subdirectory("${volk_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/deps/volk" EXCLUDE_FROM_ALL)

if(SEEDXEL_HAS_CYVEYL)
    # Cyveyl::Rhi already compiles volk.c and VMA_IMPLEMENTATION -> share its single ODR definitions!
    set(SEEDXEL_VOLK_TARGET volk::volk_headers Cyveyl::Rhi)
else()
    set(SEEDXEL_VOLK_TARGET volk::volk)
endif()

add_library(seedxel_vma INTERFACE)
target_include_directories(seedxel_vma SYSTEM INTERFACE "${vma_SOURCE_DIR}/include")
target_compile_definitions(seedxel_vma INTERFACE
    VMA_STATIC_VULKAN_FUNCTIONS=0
    VMA_DYNAMIC_VULKAN_FUNCTIONS=1
)
target_link_libraries(seedxel_vma INTERFACE ${SEEDXEL_VOLK_TARGET})

add_library(seedxel_stb INTERFACE)
target_include_directories(seedxel_stb SYSTEM INTERFACE "${stb_SOURCE_DIR}")

# --- CyMCPSDK ---
set(_seedxel_cymcp_http OFF)
if(SEEDXEL_ENABLE_HTTP_MCP)
    find_package(CURL QUIET)
    if(CURL_FOUND)
        set(_seedxel_cymcp_http ON)
        message(STATUS "Seedxel: libcurl found -> enabling CyMCP HTTP/AI/Local modules")
    else()
        message(STATUS "Seedxel: libcurl not found -> CyMCP building Core + Platform + MCP (stdio) only")
    endif()
endif()

set(CYMCP_BUILD_PLATFORM ON CACHE BOOL "" FORCE)
set(CYMCP_BUILD_MCP ON CACHE BOOL "" FORCE)
set(CYMCP_BUILD_HTTP ${_seedxel_cymcp_http} CACHE BOOL "" FORCE)
set(CYMCP_BUILD_AI ${_seedxel_cymcp_http} CACHE BOOL "" FORCE)
set(CYMCP_BUILD_LOCAL ${_seedxel_cymcp_http} CACHE BOOL "" FORCE)
set(CYMCP_BUILD_CHAT_UI OFF CACHE BOOL "" FORCE)
set(CYMCP_BUILD_CHAT_APP OFF CACHE BOOL "" FORCE)
set(CYMCP_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CYMCP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${cymcpsdk_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/deps/cymcpsdk" EXCLUDE_FROM_ALL)

# --- Studio UI dependencies (SDL3 + Dear ImGui + CyUI modules) ---
if(SEEDXEL_BUILD_STUDIO)
    seedxel_fetch_source(cyui MrMybal/CyUI 03efee03aaae4fc21321db2ef2808c2301107070 ../CyUI ../CyImgui_Interface)
    seedxel_fetch_source(imgui ocornut/imgui b916186e66aa3c02b72c6ca17455516512ed8049 ../Cyngine/third_party/_deps/imgui)

    find_package(SDL3 QUIET)
    if(NOT SDL3_FOUND)
        message(STATUS "Seedxel: SDL3 not installed on system -> fetching SDL3 release-3.2.10")
        set(SDL_SHARED OFF CACHE BOOL "" FORCE)
        set(SDL_STATIC ON CACHE BOOL "" FORCE)
        set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
        set(SDL_TESTS OFF CACHE BOOL "" FORCE)
        set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
        # The SDL archive has no .git of its own. Avoid reading Seedxel's HEAD.
        set(SDL_REVISION "SDL3-3.2.10")
        FetchContent_Declare(SDL3
            URL "https://github.com/libsdl-org/SDL/archive/refs/tags/release-3.2.10.tar.gz"
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(SDL3)
        if(SEEDXEL_PACKAGE_BUILD AND TARGET SDL3-static)
            # Keep source locations in SDL diagnostics independent of the build machine.
            if(MSVC)
                file(TO_NATIVE_PATH "${sdl3_SOURCE_DIR}" _sdl_native)
                target_compile_options(SDL3-static PRIVATE /experimental:deterministic
                    "/pathmap:${_sdl_native}=SDL3" "/pathmap:${sdl3_SOURCE_DIR}=SDL3")
            elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(SDL3-static PRIVATE "-fmacro-prefix-map=${sdl3_SOURCE_DIR}=SDL3")
            endif()
        endif()
    endif()

    add_library(seedxel_imgui STATIC
        "${imgui_SOURCE_DIR}/imgui.cpp"
        "${imgui_SOURCE_DIR}/imgui_draw.cpp"
        "${imgui_SOURCE_DIR}/imgui_tables.cpp"
        "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
        "${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp"
        "${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp"
    )
    target_include_directories(seedxel_imgui PUBLIC
        "${imgui_SOURCE_DIR}"
        "${imgui_SOURCE_DIR}/backends"
    )
    target_link_libraries(seedxel_imgui PUBLIC SDL3::SDL3 ${SEEDXEL_VOLK_TARGET})
    target_compile_definitions(seedxel_imgui PUBLIC IMGUI_IMPL_VULKAN_USE_VOLK)
    set_target_properties(seedxel_imgui PROPERTIES POSITION_INDEPENDENT_CODE ON)

    set(CYUI_IMGUI_TARGET seedxel_imgui CACHE STRING "" FORCE)
    set(CYUI_BUILD_DEMO OFF CACHE BOOL "" FORCE)
    set(CYUI_BUILD_GALLERY OFF CACHE BOOL "" FORCE)
    set(CYUI_BUILD_AUDIO OFF CACHE BOOL "" FORCE)
    set(CYUI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYUI_MODULES "Nodes;Inspector;Spreadsheet;CodeEditor;Viewport;Terminal;Diagnostics;Plots;Hierarchy;Assets;FilePicker" CACHE STRING "" FORCE)
    add_subdirectory("${cyui_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/deps/cyui" EXCLUDE_FROM_ALL)
endif()

# --- Python nanobind ---
if(SEEDXEL_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module QUIET)
    if(Python_FOUND)
        FetchContent_Declare(nanobind
            GIT_REPOSITORY "https://github.com/wjakob/nanobind.git"
            GIT_TAG "v2.5.0"
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(nanobind)
        set(SEEDXEL_HAS_PYTHON TRUE)
    else()
        message(WARNING "Seedxel: Python 3.10+ Development.Module not found -> disabling SEEDXEL_BUILD_PYTHON")
        set(SEEDXEL_HAS_PYTHON FALSE)
    endif()
endif()

# --- Optional read-only CyNNL neural runtime & trainer (never modifies upstream repo) ---
set(SEEDXEL_HAS_CYNNL FALSE)
if(SEEDXEL_WITH_CYNNL)
    set(_cynnl_src "${SEEDXEL_CYNNL_DIR}")
    if(NOT _cynnl_src)
        foreach(_cand "${PROJECT_SOURCE_DIR}/../_Cyngine/CyNNL" "${PROJECT_SOURCE_DIR}/../CyNNL")
            if(EXISTS "${_cand}/CMakeLists.txt")
                get_filename_component(_cynnl_src "${_cand}" ABSOLUTE)
                break()
            endif()
        endforeach()
    endif()
    if(_cynnl_src AND EXISTS "${_cynnl_src}/CMakeLists.txt")
        message(STATUS "Seedxel: Enabling read-only CyNNL adapter from ${_cynnl_src}")
        set(CYNNL_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
        set(CYNNL_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)
        add_subdirectory("${_cynnl_src}" "${CMAKE_BINARY_DIR}/deps/cynnl" EXCLUDE_FROM_ALL)
        if(TARGET cynnl_core)
            set(SEEDXEL_HAS_CYNNL TRUE)
        endif()
    else()
        message(STATUS "Seedxel: CyNNL local repo not found -> using built-in C++20 MLP fallback")
    endif()
endif()

# (_Cyngine pre-installed packages were discovered earlier so Cyveyl::Rhi shares volk + VMA cleanly!)

# Helper: build read-only CyNNL-based neural core libraries (CyNSD, CyNCH, CyNFS, CyNSB) without touching upstream repos
function(seedxel_add_cyn_neural_core lib_dir target_name header_ns opt_var out_has_var)
    set(${out_has_var} FALSE PARENT_SCOPE)
    if(NOT ${opt_var} OR NOT SEEDXEL_HAS_CYNNL OR NOT _sx_cyngine_root)
        return()
    endif()
    set(_src_dir "${_sx_cyngine_root}/${lib_dir}")
    if(NOT EXISTS "${_src_dir}/src/core")
        return()
    endif()
    file(GLOB _srcs CONFIGURE_DEPENDS "${_src_dir}/src/core/*.cpp")
    if(NOT _srcs)
        return()
    endif()
    # Generate version.hpp in Seedxel's binary dir (read-only upstream tree!)
    set(_gen_inc "${CMAKE_BINARY_DIR}/deps/${target_name}_inc")
    if(EXISTS "${_src_dir}/include/${header_ns}/version.hpp.in")
        set(PROJECT_VERSION_MAJOR 0)
        set(PROJECT_VERSION_MINOR 4)
        set(PROJECT_VERSION_PATCH 0)
        set(PROJECT_VERSION "0.4.0")
        configure_file("${_src_dir}/include/${header_ns}/version.hpp.in"
                       "${_gen_inc}/${header_ns}/version.hpp" @ONLY)
    endif()
    add_library(${target_name} STATIC ${_srcs})
    target_include_directories(${target_name} PUBLIC "${_src_dir}/include" "${_gen_inc}")
    target_link_libraries(${target_name} PUBLIC cynnl_core)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    set_target_properties(${target_name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(MSVC)
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    endif()
    set(${out_has_var} TRUE PARENT_SCOPE)
    message(STATUS "Seedxel: Read-only ${lib_dir} neural core adapter ENABLED")
endfunction()

seedxel_add_cyn_neural_core(CyNSD seedxel_cynsd_core cynsd SEEDXEL_WITH_CYNSD SEEDXEL_HAS_CYNSD)
seedxel_add_cyn_neural_core(CyNCH seedxel_cynch_core cynch SEEDXEL_WITH_CYNCH SEEDXEL_HAS_CYNCH)
seedxel_add_cyn_neural_core(CyNFS seedxel_cynfs_core cynfs SEEDXEL_WITH_CYNFS SEEDXEL_HAS_CYNFS)
seedxel_add_cyn_neural_core(CyNSB seedxel_cynsb_core cynsb SEEDXEL_WITH_CYNSB SEEDXEL_HAS_CYNSB)

# --- Native FBX reader (ufbx, MIT single-file C library) ---
seedxel_fetch_source(ufbx ufbx/ufbx v0.18.0)
if(EXISTS "${ufbx_SOURCE_DIR}/ufbx.c")
    add_library(seedxel_ufbx STATIC "${ufbx_SOURCE_DIR}/ufbx.c")
    target_include_directories(seedxel_ufbx PUBLIC "${ufbx_SOURCE_DIR}")
    set_target_properties(seedxel_ufbx PROPERTIES POSITION_INDEPENDENT_CODE ON)
    set(SEEDXEL_HAS_UFBX TRUE)
else()
    set(SEEDXEL_HAS_UFBX FALSE)
endif()
