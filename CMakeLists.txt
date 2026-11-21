cmake_minimum_required(VERSION 4.5)
project(swift_matrix LANGUAGES CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES ON)
set(CMAKE_CXX_MODULE_STD ON)

find_package(Threads REQUIRED)

option(NP_BUILD_TESTS "Build the matrix and CMA-ES test executables" ON)
option(NP_BUILD_EXAMPLES "Build the CMA-ES example executable" ON)
option(NP_BUILD_BENCHMARKS "Build the matrix acceleration benchmark executable" ON)
option(NP_REQUIRE_WIDE_SIMD "Fail the build when the vector backend is narrower than 128-bit AVX" ON)

# The matrix backend selects simd_traits from compiler predefined macros such as
# __AVX2__.  Turning the ISA on here is therefore mandatory for acceleration.
set(NP_SIMD_ARCH "avx2" CACHE STRING "Vector ISA used for np::Mat: avx512, avx2, sse2, native or off")
set_property(CACHE NP_SIMD_ARCH PROPERTY STRINGS avx512 avx2 sse2 native off)

if(NP_REQUIRE_WIDE_SIMD AND NP_SIMD_ARCH STREQUAL "off")
    message(FATAL_ERROR "NP_REQUIRE_WIDE_SIMD=ON forbids NP_SIMD_ARCH=off: the np::Mat SIMD backend would not accelerate.")
endif()

function(np_apply_simd target scope)
    if(MSVC)
        if(NP_SIMD_ARCH STREQUAL "avx512")
            target_compile_options(${target} ${scope} /arch:AVX512)
        elseif(NP_SIMD_ARCH STREQUAL "avx2")
            target_compile_options(${target} ${scope} /arch:AVX2)
        elseif(NP_SIMD_ARCH STREQUAL "sse2")
            target_compile_options(${target} ${scope} /arch:SSE2)
        elseif(NP_SIMD_ARCH STREQUAL "native")
            # MSVC has no /arch:native; AVX2 is the widest baseline available on
            # every current x64 toolchain.
            target_compile_options(${target} ${scope} /arch:AVX2)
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

# C++23 module interface: import np;  (partitions: :core, :compat, :cmaes)
set(NP_MODULE_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/include/np/np.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/np/np_core.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/np/np_compat.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/np/np_cmaes.hpp)
set_source_files_properties(${NP_MODULE_SOURCES} PROPERTIES
    LANGUAGE CXX
    CXX_SCAN_FOR_MODULES ON)

add_library(swift_matrix_modules STATIC)
target_sources(swift_matrix_modules PUBLIC FILE_SET CXX_MODULES FILES ${NP_MODULE_SOURCES})
target_include_directories(swift_matrix_modules PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/cmaes/include)
np_apply_simd(swift_matrix_modules PUBLIC)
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

add_library(swift_matrix INTERFACE)
target_include_directories(swift_matrix INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/cmaes/include)
target_compile_features(swift_matrix INTERFACE cxx_std_23)
target_link_libraries(swift_matrix INTERFACE swift_matrix_modules Threads::Threads)
np_apply_simd(swift_matrix INTERFACE)

add_library(swift_cmaes INTERFACE)
target_link_libraries(swift_cmaes INTERFACE swift_matrix)

if(NP_BUILD_TESTS)
    enable_testing()

    add_executable(matrix_tests matrix.cpp)
    target_link_libraries(matrix_tests PRIVATE swift_matrix)
    target_include_directories(matrix_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/deps)
    np_apply_simd(matrix_tests PRIVATE)
    if(MSVC)
        target_compile_options(matrix_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(matrix_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(cmaes_tests cmaes/tests/test_cmaes.cpp)
    target_link_libraries(cmaes_tests PRIVATE swift_cmaes)
    target_include_directories(cmaes_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(cmaes_tests PRIVATE)
    if(MSVC)
        target_compile_options(cmaes_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(cmaes_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(numpy_compat_tests tests/test_numpy_compat.cpp)
    target_link_libraries(numpy_compat_tests PRIVATE swift_matrix)
    target_include_directories(numpy_compat_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_compat_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_compat_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_compat_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(numpy_manipulation_tests tests/test_numpy_manipulation.cpp)
    target_link_libraries(numpy_manipulation_tests PRIVATE swift_matrix)
    target_include_directories(numpy_manipulation_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_manipulation_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_manipulation_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_manipulation_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(numpy_linalg_tests tests/test_numpy_linalg.cpp)
    target_link_libraries(numpy_linalg_tests PRIVATE swift_matrix)
    target_include_directories(numpy_linalg_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_linalg_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_linalg_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_linalg_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(module_smoke_tests tests/test_modules.cpp)
    target_link_libraries(module_smoke_tests PRIVATE swift_matrix_modules)
    if(MSVC)
        target_compile_options(module_smoke_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(module_smoke_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME module_smoke_tests COMMAND module_smoke_tests)

    add_test(NAME matrix_tests COMMAND matrix_tests)
    add_test(NAME cmaes_tests COMMAND cmaes_tests)
    add_test(NAME numpy_compat_tests COMMAND numpy_compat_tests)
    add_test(NAME numpy_manipulation_tests COMMAND numpy_manipulation_tests)
    add_test(NAME numpy_linalg_tests COMMAND numpy_linalg_tests)

    add_executable(numpy_fft_tests tests/test_numpy_fft_random_poly.cpp)
    target_link_libraries(numpy_fft_tests PRIVATE swift_matrix)
    target_include_directories(numpy_fft_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_fft_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_fft_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_fft_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME numpy_fft_tests COMMAND numpy_fft_tests)

    add_executable(numpy_extras_tests tests/test_numpy_extras.cpp)
    target_link_libraries(numpy_extras_tests PRIVATE swift_matrix)
    target_include_directories(numpy_extras_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_extras_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_extras_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_extras_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME numpy_extras_tests COMMAND numpy_extras_tests)

    add_executable(numpy_extras2_tests tests/test_numpy_extras2.cpp)
    target_link_libraries(numpy_extras2_tests PRIVATE swift_matrix)
    target_include_directories(numpy_extras2_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_extras2_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_extras2_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_extras2_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME numpy_extras2_tests COMMAND numpy_extras2_tests)

    add_executable(numpy_extras3_tests tests/test_numpy_extras3.cpp)
    target_link_libraries(numpy_extras3_tests PRIVATE swift_matrix)
    target_include_directories(numpy_extras3_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_extras3_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_extras3_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_extras3_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME numpy_extras3_tests COMMAND numpy_extras3_tests)

    add_executable(numpy_extras4_tests tests/test_numpy_extras4.cpp)
    target_link_libraries(numpy_extras4_tests PRIVATE swift_matrix)
    target_include_directories(numpy_extras4_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_extras4_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_extras4_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_extras4_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME numpy_extras4_tests COMMAND numpy_extras4_tests)

    add_executable(numpy_extras5_tests tests/test_numpy_extras5.cpp)
    target_link_libraries(numpy_extras5_tests PRIVATE swift_matrix)
    target_include_directories(numpy_extras5_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_extras5_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_extras5_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_extras5_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME numpy_extras5_tests COMMAND numpy_extras5_tests)

    add_executable(numpy_extras6_tests tests/test_numpy_extras6.cpp)
    target_link_libraries(numpy_extras6_tests PRIVATE swift_matrix)
    target_include_directories(numpy_extras6_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(numpy_extras6_tests PRIVATE)
    if(MSVC)
        target_compile_options(numpy_extras6_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(numpy_extras6_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME numpy_extras6_tests COMMAND numpy_extras6_tests)

    add_executable(view_manipulation_tests tests/test_view_manipulation.cpp)
    target_link_libraries(view_manipulation_tests PRIVATE swift_matrix)
    target_include_directories(view_manipulation_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(view_manipulation_tests PRIVATE)
    if(MSVC)
        target_compile_options(view_manipulation_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(view_manipulation_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME view_manipulation_tests COMMAND view_manipulation_tests)

    add_executable(view_linalg_tests tests/test_view_linalg.cpp)
    target_link_libraries(view_linalg_tests PRIVATE swift_matrix)
    target_include_directories(view_linalg_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(view_linalg_tests PRIVATE)
    if(MSVC)
        target_compile_options(view_linalg_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(view_linalg_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME view_linalg_tests COMMAND view_linalg_tests)

    add_executable(view_fft_poly_tests tests/test_view_fft_poly.cpp)
    target_link_libraries(view_fft_poly_tests PRIVATE swift_matrix)
    target_include_directories(view_fft_poly_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(view_fft_poly_tests PRIVATE)
    if(MSVC)
        target_compile_options(view_fft_poly_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(view_fft_poly_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME view_fft_poly_tests COMMAND view_fft_poly_tests)

    add_executable(view_extras_tests tests/test_view_extras.cpp)
    target_link_libraries(view_extras_tests PRIVATE swift_matrix)
    target_include_directories(view_extras_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(view_extras_tests PRIVATE)
    if(MSVC)
        target_compile_options(view_extras_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(view_extras_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME view_extras_tests COMMAND view_extras_tests)

    add_executable(mat_view_tests tests/test_mat_view.cpp)
    target_link_libraries(mat_view_tests PRIVATE swift_matrix)
    target_include_directories(mat_view_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    np_apply_simd(mat_view_tests PRIVATE)
    if(MSVC)
        target_compile_options(mat_view_tests PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(mat_view_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME mat_view_tests COMMAND mat_view_tests)
endif()

if(NP_BUILD_EXAMPLES)
    add_executable(cmaes_example cmaes/examples/example_sphere.cpp)
    target_link_libraries(cmaes_example PRIVATE swift_cmaes)
    target_include_directories(cmaes_example PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/deps)
    np_apply_simd(cmaes_example PRIVATE)
    if(MSVC)
        target_compile_options(cmaes_example PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(cmaes_example PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(NP_BUILD_TESTS)
        add_test(NAME cmaes_example COMMAND cmaes_example)
    endif()
endif()

if(NP_BUILD_BENCHMARKS)
    add_executable(matrix_benchmark benchmarks/matrix_benchmark.cpp)
    target_link_libraries(matrix_benchmark PRIVATE swift_matrix)
    target_include_directories(matrix_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/deps)
    np_apply_simd(matrix_benchmark PRIVATE)
    if(MSVC)
        target_compile_options(matrix_benchmark PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(matrix_benchmark PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(mat_view_benchmark benchmarks/mat_view_benchmark.cpp)
    target_link_libraries(mat_view_benchmark PRIVATE swift_matrix)
    target_include_directories(mat_view_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/deps)
    np_apply_simd(mat_view_benchmark PRIVATE)
    if(MSVC)
        target_compile_options(mat_view_benchmark PRIVATE /utf-8 /W4 /permissive-)
    else()
        target_compile_options(mat_view_benchmark PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()