cmake_minimum_required(VERSION 3.16)
project(repvit_manual CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization flags for ARM (Raspberry Pi / Apple Silicon)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native -ffast-math -funroll-loops")

add_executable(repvit_manual main.cpp repvit.cpp)
target_include_directories(repvit_manual PRIVATE ${CMAKE_SOURCE_DIR})
