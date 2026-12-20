# Option P M0: build the engine host and its own tests (ps2host_tests) without a game.
# Same compiler settings as every port (host/port_defaults.cmake: static runtime, path scrub, no fused multiply-add
# on any compiler). Configure with clang-cl + Ninja, build only the target ps2host_tests, -j2.

cmake_minimum_required(VERSION 3.20)
project(option_p_host_tests LANGUAGES C CXX)

get_filename_component(repo_root ${CMAKE_CURRENT_LIST_DIR}/../../.. ABSOLUTE)
include(${repo_root}/host/port_defaults.cmake)
ps2_port_defaults(ROOT ${repo_root} NO_RC)

add_subdirectory(${repo_root}/host ${CMAKE_BINARY_DIR}/ps2host)
