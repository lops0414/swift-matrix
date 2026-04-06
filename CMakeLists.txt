cmake_minimum_required(VERSION 3.15)
project(matrix LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_executable(matrix matrix.cpp)
target_link_libraries(matrix PRIVATE Threads::Threads)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(matrix PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_compile_options(-O3 -march=native -ffast-math)