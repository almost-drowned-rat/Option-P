# The settings every port's CMakeLists.txt wrote again word for word (consolidation Z25, toolkit_rules.md rule 6):
# a port includes this file and calls ps2_port_defaults() BEFORE add_subdirectory(engine/host), so the toolkit's
# libraries are built under the same settings as the port's own sources.
#
#   include(${CMAKE_CURRENT_LIST_DIR}/../../../engine/host/port_defaults.cmake)
#   ps2_port_defaults(ROOT ${CMAKE_CURRENT_LIST_DIR}/../../..)
#   add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../../../engine/host ${CMAKE_BINARY_DIR}/ps2host)
#   ps2_add_port(...)
#
# A macro, not a function: the settings belong to the calling directory (and the toolkit's below it).
#   ROOT   the repository's root (default: three folders above the calling CMakeLists.txt, games/<g>/port)
#   NO_RC  no RC language (a build without an icon: the host's own tests)
#
# What it sets:
#   - RC on Windows (the icon and version).
#   - /MT: the C and C++ runtime linked in - the executable runs on a Windows without the Visual C++
#     redistributable; every library here built so too.
#   - Source names (__FILE__) from the repository's root, not the folder it was built in: a release names no one's
#     folders (clang-cl and clang/gcc: -ffile-prefix-map, both ways a path is written; MSVC: /d1trimfile).
#   - No multiply-add fused into one rounding (MSVC fuses none): the game's floats, and the software GS's, as MSVC's
#     build has them - clang-cl AND clang/gcc (Linux, Android). The ports' copies set it for clang-cl only, while
#     Linux and Android build with clang, whose C++ default fuses (-ffp-contract=on) next to -mfma (host
#     CMakeLists.txt, AVX2 builds) or on aarch64 always: their floats could round differently from Windows'.
macro(ps2_port_defaults)
    cmake_parse_arguments(_ps2pd "NO_RC" "ROOT" "" ${ARGN})
    if(WIN32 AND NOT _ps2pd_NO_RC)
        enable_language(RC)
    endif()
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    if(_ps2pd_ROOT)
        get_filename_component(_ps2pd_root "${_ps2pd_ROOT}" ABSOLUTE)
    else()
        get_filename_component(_ps2pd_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
    endif()
    file(TO_NATIVE_PATH "${_ps2pd_root}/" _ps2pd_root_native)
    if(MSVC)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            add_compile_options("/clang:-ffile-prefix-map=${_ps2pd_root}/=" "/clang:-ffile-prefix-map=${_ps2pd_root_native}="
                                "/clang:-ffp-contract=off")
        else()
            add_compile_options("/d1trimfile:${_ps2pd_root_native}")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        add_compile_options("-ffile-prefix-map=${_ps2pd_root}/=" "-ffp-contract=off")
    endif()
endmacro()
