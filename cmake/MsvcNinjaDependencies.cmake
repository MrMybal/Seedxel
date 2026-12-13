# Ensures Ninja tracks MSVC /showIncludes header dependencies cleanly on localized Windows installs.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
foreach(language C CXX)
    set(CMAKE_${language}_COMPILER_LAUNCHER
        "${CMAKE_COMMAND}" -E env VSLANG=1033 ${CMAKE_${language}_COMPILER_LAUNCHER})
endforeach()

set(_probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/SeedxelIncludeProbe")
file(MAKE_DIRECTORY "${_probe}")
file(WRITE "${_probe}/Header.h" "// Dependency probe\n")
file(WRITE "${_probe}/Probe.cpp" "#include \"Header.h\"\n")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env VSLANG=1033 "${CMAKE_CXX_COMPILER}"
    /nologo /showIncludes /c "/Fo${_probe}/Probe.obj" "${_probe}/Probe.cpp"
    OUTPUT_VARIABLE _out ERROR_VARIABLE _err RESULT_VARIABLE _status ENCODING NONE)
if(NOT _status EQUAL 0)
    message(FATAL_ERROR "Cannot detect MSVC dependency output: ${_err}")
endif()
string(REGEX MATCH "[^\r\n]*[A-Za-z]:[/\\\\][^\r\n]*Header\\.h" _inc_line "${_out}\n${_err}")
if(_inc_line)
    string(REGEX REPLACE "[A-Za-z]:[/\\\\].*$" "" CMAKE_CL_SHOWINCLUDES_PREFIX "${_inc_line}")
endif()
