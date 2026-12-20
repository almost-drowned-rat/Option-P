# The port's display on the GPU: SDL3 for the window, input and events, Vulkan
# for the picture. Vulkan reaches every platform the port aims at - Windows,
# Linux and Android natively, macOS through MoltenVK - and gives the control a GS
# renderer needs; SDL3 hides each platform's window and input. Both come from
# their releases at configure time (FetchContent), so nothing is installed on
# the machine and nothing of theirs is committed.
#
# Stage one presents the software GS's picture (a copy and a scaled blit, no
# shaders). The GPU GS renderer builds on this device and swapchain.

cmake_minimum_required(VERSION 3.20)
project(ps2gpu CXX C)

include(FetchContent)
set(FETCHCONTENT_QUIET ON)

FetchContent_Declare(vulkan_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG v1.4.363
    GIT_SHALLOW TRUE)
FetchContent_Declare(volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG vulkan-sdk-1.4.363.0
    GIT_SHALLOW TRUE)
FetchContent_Declare(sdl3
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG release-3.4.18
    GIT_SHALLOW TRUE)

if(ANDROID)                     # (SDL's Java side loads libSDL3.so: one SDL for the activity and the game)
    set(SDL_SHARED ON CACHE BOOL "" FORCE)
    set(SDL_STATIC OFF CACHE BOOL "" FORCE)
else()
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    set(SDL_STATIC ON CACHE BOOL "" FORCE)
endif()
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
set(VOLK_PULL_IN_VULKAN ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(vulkan_headers)
set(VOLK_HEADERS_ONLY OFF CACHE BOOL "" FORCE)
set(VULKAN_HEADERS_INSTALL_DIR "${vulkan_headers_SOURCE_DIR}" CACHE PATH "" FORCE)
FetchContent_MakeAvailable(volk sdl3)
if(ANDROID AND NOT TARGET SDL3::SDL3-static)
    add_library(SDL3::SDL3-static ALIAS SDL3-shared)   # (the engine's targets name the static one)
endif()

# Shaders: GLSL compiled to SPIR-V at build time by glslang, from its release
# like the others, and embedded as arrays (glslang --vn).
FetchContent_Declare(glslang
    GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
    GIT_TAG vulkan-sdk-1.4.363.0
    GIT_SHALLOW TRUE)
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES ON CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glslang)
# The shader compiler: glslang's own build - or, where the target's binaries cannot run here (Android), the build
# machine's glslang (PS2GPU_GLSLANG, found by itself when cross-compiling)
if(CMAKE_SYSTEM_NAME STREQUAL "Android" AND NOT PS2GPU_GLSLANG)
    find_program(PS2GPU_GLSLANG NAMES glslang glslangValidator REQUIRED NO_CMAKE_FIND_ROOT_PATH)
endif()
if(PS2GPU_GLSLANG)
    set(ps2gpu_glslang_exe ${PS2GPU_GLSLANG})
    set(ps2gpu_glslang_dep)
else()
    set(ps2gpu_glslang_exe $<TARGET_FILE:glslang-standalone>)
    set(ps2gpu_glslang_dep glslang-standalone)
endif()
# Each shader twice (the Vulkan floor, the maintainer 2026-12-13: 1.3 core, or 1.1 / 1.2 with extensions): the
# commands below call glslang as for Vulkan 1.3; cmake/spirv_pair.cmake runs it for 1.3 and for 1.1 and writes both
# modules into the header (spirv_<name> / spv_bytes_<name> pick the device's at run time).
set(ps2gpu_glslang ${CMAKE_COMMAND} -DPS2GPU_GLSLANG_EXE=${ps2gpu_glslang_exe}
    -P ${CMAKE_CURRENT_LIST_DIR}/cmake/spirv_pair.cmake --)
list(APPEND ps2gpu_glslang_dep ${CMAKE_CURRENT_LIST_DIR}/cmake/spirv_pair.cmake)

set(PS2GPU_SHADER_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${PS2GPU_SHADER_DIR})
set(PS2GPU_SHADER_HEADERS)
# What the shaders include: each one is rebuilt when any of these changes.
set(PS2GPU_SHADER_INCLUDES ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_address.glsl ${CMAKE_CURRENT_LIST_DIR}/shaders/scale.glsl
    ${CMAKE_CURRENT_LIST_DIR}/shaders/smaa_common.glsl ${CMAKE_CURRENT_LIST_DIR}/third_party/smaa/SMAA.glsl
    ${CMAKE_CURRENT_LIST_DIR}/shaders/zviews.glsl)
foreach(shader gs.vert gs.frag date.vert date.frag swizzle.comp decode.comp depth_load.frag patch.comp shuffle.comp
               shuffle16.comp convert.comp
               zconvert.comp zload.frag zop.frag zop_table.comp softdate.comp fxaa.comp downsample.comp
               smaa_edges.comp smaa_weights.comp smaa_blend.comp bloom.comp label.comp)
    string(REPLACE "." "_" name ${shader})
    set(out ${PS2GPU_SHADER_DIR}/${name}.h)
    add_custom_command(OUTPUT ${out}
        COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 --vn spirv_${name}
                -I${CMAKE_CURRENT_LIST_DIR}/third_party/smaa
                -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/${shader}
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/${shader} ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
        COMMENT "glslang ${shader}")
    list(APPEND PS2GPU_SHADER_HEADERS ${out})
endforeach()
# The fragment shader without its second output, for devices without
# dual-source blending.
set(out ${PS2GPU_SHADER_DIR}/gs_frag_single.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DSINGLE_OUTPUT --vn spirv_gs_frag_single
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/gs.frag
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/gs.frag ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang gs.frag (single output)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# SMAA's edges stored as RG8 (where the device can store that format).
set(out ${PS2GPU_SHADER_DIR}/smaa_edges_rg8.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DEDGES_RG8 --vn spirv_smaa_edges_rg8
            -I${CMAKE_CURRENT_LIST_DIR}/third_party/smaa
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/smaa_edges.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/smaa_edges.comp ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang smaa_edges.comp (RG8)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# PointwiseDepth's pass reading its mapping from a table (zop_table.comp's).
set(out ${PS2GPU_SHADER_DIR}/zop_frag_table.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DZOP_TABLE --vn spirv_zop_frag_table
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/zop.frag
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/zop.frag ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang zop.frag (from a table)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# ...and each pixel from its own (an integer scale over whole pages: the table's mapping is the pixel's own).
set(out ${PS2GPU_SHADER_DIR}/zop_frag_own.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DZOP_OWN --vn spirv_zop_frag_own
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/zop.frag
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/zop.frag ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang zop.frag (each pixel its own)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# ...with ZOP PAIR's check (a pixel on its own that would not come back the same sets the pair's flag),
set(out ${PS2GPU_SHADER_DIR}/zop_frag_check.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DZOP_OWN -DZOP_CHECK --vn spirv_zop_frag_check
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/zop.frag
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/zop.frag ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang zop.frag (each pixel its own, the pair's check)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# ...and the pair's second over the strips alone (zop_pair.vert).
set(out ${PS2GPU_SHADER_DIR}/zop_pair_vert.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 --vn spirv_zop_pair_vert
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/zop_pair.vert
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/zop_pair.vert ${ps2gpu_glslang_dep}
    COMMENT "glslang zop_pair.vert")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# PS2HOST_GPU_WHATIF=minfrag's fragment shader (gs_min.frag), as gs.frag: two outputs, and one.
foreach(variant dual single)
    set(out ${PS2GPU_SHADER_DIR}/gs_min_frag_${variant}.h)
    if(variant STREQUAL "single")
        set(define -DSINGLE_OUTPUT)
    else()
        set(define -DDUAL_OUTPUT)
    endif()
    add_custom_command(OUTPUT ${out}
        COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 ${define} --vn spirv_gs_min_frag_${variant}
                -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_min.frag
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/gs_min.frag ${ps2gpu_glslang_dep}
        COMMENT "glslang gs_min.frag (${variant})")
    list(APPEND PS2GPU_SHADER_HEADERS ${out})
endforeach()
# The 16-bit shuffle from a depth buffer itself (a Z16 texture over it; the words' top byte of a Z24 one from memory).
set(out ${PS2GPU_SHADER_DIR}/shuffle16_depth_comp.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DDEPTH_SOURCE --vn spirv_shuffle16_depth_comp
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/shuffle16.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/shuffle16.comp ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang shuffle16.comp (from a depth buffer)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# The 16-bit shuffle through the images' R32_UINT views (their words as they are, no float conversion; P1 2026-12-11).
set(out ${PS2GPU_SHADER_DIR}/shuffle16_words_comp.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DWORDS --vn spirv_shuffle16_words_comp
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/shuffle16.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/shuffle16.comp ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang shuffle16.comp (32-bit words)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# The 16-bit shuffle (RGBA8, and through the words) and the view conversion from a source that is no storage image,
# sampled (P 2026-12-15, PS2HOST_GPU_TARGET_STORAGE=0).
foreach(variant shuffle16_sampled shuffle16_sampled_words convert_sampled)
    set(out ${PS2GPU_SHADER_DIR}/${variant}_comp.h)
    if(variant STREQUAL "convert_sampled")
        set(source convert.comp)
        set(define -DSAMPLED_SOURCE)
    elseif(variant STREQUAL "shuffle16_sampled_words")
        set(source shuffle16.comp)
        set(define -DSAMPLED_SOURCE -DWORDS)
    else()
        set(source shuffle16.comp)
        set(define -DSAMPLED_SOURCE)
    endif()
    add_custom_command(OUTPUT ${out}
        COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 ${define} --vn spirv_${variant}_comp
                -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/${source}
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/${source} ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
        COMMENT "glslang ${source} (${variant}: the source sampled)")
    list(APPEND PS2GPU_SHADER_HEADERS ${out})
endforeach()
# The 16-bit shuffles' moves and whole swaps as a fragment draw into the target (P 2026-12-15, PS2HOST_GPU_SHUFFLE_DRAWS):
# the same source as a fragment shader - from a colour image, and from a depth buffer; and the target its own source
# read as an input attachment (PS2HOST_GPU_TARGET_USAGE=input).
# (chain_draw / depth_chain_draw, PS2HOST_GPU_SHUFFLE_CHAIN: consecutive shuffles on one target as one draw.)
foreach(variant draw depth_draw input_draw chain_draw depth_chain_draw)
    set(out ${PS2GPU_SHADER_DIR}/shuffle16_${variant}_frag.h)
    if(variant STREQUAL "depth_draw")
        set(define -DDEPTH_SOURCE)
    elseif(variant STREQUAL "input_draw")
        set(define -DINPUT_SELF)
    elseif(variant STREQUAL "chain_draw")
        set(define -DINPUT_SELF -DCHAIN)
    elseif(variant STREQUAL "depth_chain_draw")
        set(define -DDEPTH_SOURCE -DCHAIN)
    else()
        set(define)
    endif()
    add_custom_command(OUTPUT ${out}
        COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -S frag -DFRAGMENT ${define}
                --vn spirv_shuffle16_${variant}_frag
                -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/shuffle16.comp
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/shuffle16.comp ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
        COMMENT "glslang shuffle16.comp (${variant}, a fragment shader)")
    list(APPEND PS2GPU_SHADER_HEADERS ${out})
endforeach()
# Depth into a colour target that is no storage image, drawn (P 2026-12-15, PS2HOST_GPU_TARGET_STORAGE=0): zconvert.comp
# as a fragment shader.
set(out ${PS2GPU_SHADER_DIR}/zconvert_draw_frag.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -S frag -DFRAGMENT --vn spirv_zconvert_draw_frag
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/zconvert.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/zconvert.comp ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang zconvert.comp (a fragment shader)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# The swizzle straight to and from a colour target (a storage image).
set(out ${PS2GPU_SHADER_DIR}/swizzle_image_comp.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DIMAGE --vn spirv_swizzle_image_comp
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang swizzle.comp (a target's image)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# ...to memory from a target that is no storage image, sampled (P 2026-12-15, PS2HOST_GPU_TARGET_STORAGE=0).
set(out ${PS2GPU_SHADER_DIR}/swizzle_sampled_comp.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DIMAGE_SAMPLED --vn spirv_swizzle_sampled_comp
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang swizzle.comp (a target's image, sampled)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# The texture decode straight into a texture's image (a storage image).
set(out ${PS2GPU_SHADER_DIR}/decode_image_comp.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DTO_IMAGE --vn spirv_decode_image_comp
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/decode.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/decode.comp ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang decode.comp (into a texture's image)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# ...and from a depth buffer, sampled.
set(out ${PS2GPU_SHADER_DIR}/swizzle_depth_comp.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DDEPTH_IMAGE --vn spirv_swizzle_depth_comp
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/swizzle.comp ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang swizzle.comp (a depth buffer)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# ...and blending in the shader, from a copy of the target (a factor over 1).
set(out ${PS2GPU_SHADER_DIR}/gs_frag_blend.h)
add_custom_command(OUTPUT ${out}
    COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -DSHADER_BLEND --vn spirv_gs_frag_blend
            -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/gs.frag
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/gs.frag ${PS2GPU_SHADER_INCLUDES} ${ps2gpu_glslang_dep}
    COMMENT "glslang gs.frag (blending in the shader)")
list(APPEND PS2GPU_SHADER_HEADERS ${out})
# UPSCALING: FSR 1's two passes (third_party/fidelityfx_fsr1).
foreach(pass easu rcas)
    string(TOUPPER ${pass} define)
    set(out ${PS2GPU_SHADER_DIR}/fsr_${pass}_comp.h)
    add_custom_command(OUTPUT ${out}
        COMMAND ${ps2gpu_glslang} -V --target-env vulkan1.3 -D${define} --vn spirv_fsr_${pass}_comp
                -I${CMAKE_CURRENT_LIST_DIR}/third_party/fidelityfx_fsr1
                -o ${out} ${CMAKE_CURRENT_LIST_DIR}/shaders/fsr.comp
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/shaders/fsr.comp ${CMAKE_CURRENT_LIST_DIR}/third_party/fidelityfx_fsr1/ffx_a.h
                ${CMAKE_CURRENT_LIST_DIR}/third_party/fidelityfx_fsr1/ffx_fsr1.h ${ps2gpu_glslang_dep}
        COMMENT "glslang fsr.comp (${pass})")
    list(APPEND PS2GPU_SHADER_HEADERS ${out})
endforeach()
add_custom_target(ps2gpu_shaders DEPENDS ${PS2GPU_SHADER_HEADERS})

add_library(ps2gpu STATIC
    ${CMAKE_CURRENT_LIST_DIR}/src/vulkan_display.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/gpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/gs_renderer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/src/threaded_renderer.cpp)
add_dependencies(ps2gpu ps2gpu_shaders)
target_include_directories(ps2gpu PUBLIC ${CMAKE_CURRENT_LIST_DIR}/include PRIVATE ${PS2GPU_SHADER_DIR}
                           ${CMAKE_CURRENT_LIST_DIR}/third_party/smaa)
target_compile_features(ps2gpu PUBLIC cxx_std_17)
target_link_libraries(ps2gpu PUBLIC SDL3::SDL3-static PRIVATE volk::volk Vulkan::Headers)
# The operating system's timers and thread priorities (engine/platform), shared with the host.
if(NOT TARGET ps2platform)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../platform ${CMAKE_BINARY_DIR}/ps2platform)
endif()
target_link_libraries(ps2gpu PRIVATE ps2platform)
if(MSVC)
    target_compile_options(ps2gpu PRIVATE /W3 /Z7)        # symbols for --sample, as ps2host has
endif()

add_executable(ps2gpu_smoke ${CMAKE_CURRENT_LIST_DIR}/tests/display_smoke.cpp)
target_link_libraries(ps2gpu_smoke PRIVATE ps2gpu)
add_executable(ps2gpu_window_test ${CMAKE_CURRENT_LIST_DIR}/tests/display_window_test.cpp)
target_link_libraries(ps2gpu_window_test PRIVATE ps2gpu)
add_executable(ps2gpu_tests ${CMAKE_CURRENT_LIST_DIR}/tests/renderer_tests.cpp)
target_link_libraries(ps2gpu_tests PRIVATE ps2gpu)
