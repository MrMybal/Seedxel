# Only the SeedxelPayload component goes to CyInstaller. Keep dependency
# install rules, tests, local caches and the separate MIT Unreal plugin out.
set(component SeedxelPayload)
install(TARGETS seedxel-studio seedxel-cli RUNTIME DESTINATION bin COMPONENT ${component})
if(TARGET seedxel_py)
    install(TARGETS seedxel_py LIBRARY DESTINATION python COMPONENT ${component}
            RUNTIME DESTINATION python COMPONENT ${component})
endif()
install(DIRECTORY "${CMAKE_BINARY_DIR}/shaders/" DESTINATION shaders COMPONENT ${component}
        FILES_MATCHING PATTERN "*.spv")
install(DIRECTORY Documentation DESTINATION . COMPONENT ${component})
install(DIRECTORY assets/presets DESTINATION assets COMPONENT ${component})
install(DIRECTORY scripts/genai_bridge DESTINATION scripts COMPONENT ${component}
        FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY python/seedxel_ai DESTINATION python COMPONENT ${component}
        FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(FILES LICENSE README.md README.fr.md VERSION.md VERSION.fr.md CHANGELOG.md
        DESTINATION . COMPONENT ${component})

# Runtime compilation of wrangles and PCG kernels uses the matching Slang toolchain.
install(PROGRAMS "${SLANGC_EXECUTABLE}" DESTINATION slang/bin COMPONENT ${component})
if(WIN32)
    install(DIRECTORY "${SEEDXEL_SLANG_ROOT}/bin/" DESTINATION slang/bin COMPONENT ${component}
            FILES_MATCHING PATTERN "slang*.dll")
else()
    install(DIRECTORY "${SEEDXEL_SLANG_ROOT}/lib/" DESTINATION slang/lib COMPONENT ${component}
            FILES_MATCHING PATTERN "libslang*.so*")
endif()
foreach(notice LICENSE LICENSES third-party-notices)
    if(IS_DIRECTORY "${SEEDXEL_SLANG_ROOT}/${notice}")
        install(DIRECTORY "${SEEDXEL_SLANG_ROOT}/${notice}" DESTINATION slang COMPONENT ${component})
    elseif(EXISTS "${SEEDXEL_SLANG_ROOT}/${notice}")
        install(FILES "${SEEDXEL_SLANG_ROOT}/${notice}" DESTINATION slang COMPONENT ${component})
    endif()
endforeach()

if(SEEDXEL_HAS_CYVEYL)
    install(DIRECTORY "${Cyveyl_SHADERS_DIR}/" DESTINATION cyveyl/shaders COMPONENT ${component})
    install(DIRECTORY "${Cyveyl_SPIRV_DIR}/" DESTINATION cyveyl/spv COMPONENT ${component})
    install(DIRECTORY "${Cyprisme_SHADERS_DIR}/" DESTINATION cyprisme/shaders COMPONENT ${component})
    install(DIRECTORY "${Cyprisme_SHARED_HEADERS_DIR}/" DESTINATION cyprisme/shared COMPONENT ${component})
    foreach(lib Cyveyl Cyprisme)
        get_filename_component(share "${${lib}_SHADERS_DIR}" DIRECTORY)
        install(FILES "${share}/LICENSE" "${share}/Licensing.md" DESTINATION "licenses/${lib}" COMPONENT ${component})
        install(DIRECTORY "${share}/licenses" DESTINATION "licenses/${lib}" COMPONENT ${component})
    endforeach()
endif()

if(MSVC)
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
    include(InstallRequiredSystemLibraries)
    # Portable installs cannot run prerequisites. Each executable needs its local CRT.
    foreach(dir bin slang/bin)
        install(FILES ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION ${dir} COMPONENT ${component})
    endforeach()
    if(TARGET seedxel_py)
        install(FILES ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION python COMPONENT ${component})
    endif()
    install(FILES $<TARGET_RUNTIME_DLLS:seedxel-studio> DESTINATION bin COMPONENT ${component})
endif()
