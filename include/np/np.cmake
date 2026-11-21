# Swift-matrix consumer include file.
#
# Usable from a parent, child or sibling CMake project:
#
#   include("<path>/include/np/np.cmake")
#   target_link_libraries(app PRIVATE swift_matrix_modules)  # import np;
#
# All include paths are derived from this file's location.

if(CMAKE_VERSION VERSION_LESS 4.5)
    message(FATAL_ERROR "swift-matrix modules require CMake 4.5+ (found ${CMAKE_VERSION})")
endif()

get_filename_component(_np_include_dir "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(_np_module_dir "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
get_filename_component(_np_root_dir "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES ON)
set(CMAKE_CXX_MODULE_STD ON)

if(NOT TARGET Threads::Threads)
    find_package(Threads REQUIRED)
endif()

set(NP_SIMD_ARCH "avx2" CACHE STRING "Vector ISA used for np::Mat: avx512, avx2, sse2, native or off")
set_property(CACHE NP_SIMD_ARCH PROPERTY STRINGS avx512 avx2 sse2 native off)
option(NP_REQUIRE_WIDE_SIMD "Require the wide SIMD backend" ON)

function(_np_apply_simd target scope)
    if(MSVC)
        if(NP_SIMD_ARCH STREQUAL "avx512")
            target_compile_options(${target} ${scope} /arch:AVX512)
        elseif(NP_SIMD_ARCH STREQUAL "avx2" OR NP_SIMD_ARCH STREQUAL "native")
            target_compile_options(${target} ${scope} /arch:AVX2)
        elseif(NP_SIMD_ARCH STREQUAL "sse2")
            target_compile_options(${target} ${scope} /arch:SSE2)
        endif()
    else()
        if(NP_SIMD_ARCH STREQUAL "avx512")
            target_compile_options(${target} ${scope} -mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma)
        elseif(NP_SIMD_ARCH STREQUAL "avx2")
            target_compile_options(${target} ${scope} -mavx2 -mfma)
        elseif(NP_SIMD_ARCH STREQUAL "sse2")
            target_compile_options(${target} ${scope} -msse2)
        elseif(NP_SIMD_ARCH STREQUAL "native")
            target_compile_options(${target} ${scope} -march=native)
        endif()
    endif()
    target_compile_definitions(${target} ${scope} NP_SIMD_ARCH_NAME="${NP_SIMD_ARCH}")
    if(NP_REQUIRE_WIDE_SIMD)
        target_compile_definitions(${target} ${scope} NP_REQUIRE_WIDE_SIMD=1)
    endif()
endfunction()

if(NOT TARGET swift_matrix_modules)
    set(_np_module_sources
        "${_np_module_dir}/np.hpp"
        "${_np_module_dir}/np_core.hpp"
        "${_np_module_dir}/np_compat.hpp")
    set_source_files_properties(${_np_module_sources} PROPERTIES
        LANGUAGE CXX
        CXX_SCAN_FOR_MODULES ON)
    add_library(swift_matrix_modules STATIC)
    target_sources(swift_matrix_modules
        PUBLIC FILE_SET CXX_MODULES
        TYPE CXX_MODULES
        BASE_DIRS "${_np_module_dir}"
        FILES ${_np_module_sources})
    target_include_directories(swift_matrix_modules PUBLIC
        "${_np_include_dir}"
        "${_np_root_dir}/cmaes/include")
    _np_apply_simd(swift_matrix_modules PUBLIC)
    set_target_properties(swift_matrix_modules PROPERTIES
        LINKER_LANGUAGE CXX
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        CXX_SCAN_FOR_MODULES ON
        CXX_MODULE_STD ON)
    if(MSVC)
        target_compile_options(swift_matrix_modules PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(swift_matrix_modules PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

if(NOT TARGET swift_matrix)
    add_library(swift_matrix INTERFACE)
    target_include_directories(swift_matrix INTERFACE
        "${_np_include_dir}"
        "${_np_root_dir}/cmaes/include")
    target_compile_features(swift_matrix INTERFACE cxx_std_23)
    target_link_libraries(swift_matrix INTERFACE swift_matrix_modules Threads::Threads)
    _np_apply_simd(swift_matrix INTERFACE)
endif()

if(NOT TARGET np::np)
    add_library(np::np ALIAS swift_matrix_modules)
endif()
if(NOT TARGET np::headers)
    add_library(np::headers ALIAS swift_matrix)
endif()