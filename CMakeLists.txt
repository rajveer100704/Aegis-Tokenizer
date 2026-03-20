cmake_minimum_required(VERSION 3.14)
project(aegis_tokenizer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Dependencies
find_package(Threads REQUIRED)

# PCRE2 (Assuming it's installed on the system as per previous build instructions)
# In a real FAANG-grade setup, we might use FetchContent for PCRE2 as well
find_path(PCRE2_INCLUDE_DIR pcre2.h)
find_library(PCRE2_LIBRARY pcre2-8)

# pybind11 Integration
include(FetchContent)
FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG        v2.11.1
)

# PCRE2 Integration (for portability)
FetchContent_Declare(
  pcre2
  GIT_REPOSITORY https://github.com/PCRE2/pcre2.git
  GIT_TAG        pcre2-10.42
)

# Ensure PCRE2 builds with the right options
set(PCRE2_BUILD_PCRE2_8 ON CACHE BOOL "" FORCE)
set(PCRE2_BUILD_PCRE2_16 OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_PCRE2_32 OFF CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_UNICODE ON CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(pybind11 pcre2)

# Core Library
add_library(bpe_core
    src/utils/byte_encoder.cpp
    src/utils/thread_pool.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/trainer/streaming_trainer.cpp
)

target_include_directories(bpe_core PUBLIC 
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(bpe_core PRIVATE 
    Threads::Threads
    pcre2-8
)

# Python Module
pybind11_add_module(aegis_tokenizer src/python/bindings.cpp)
target_link_libraries(parallel_bpe PRIVATE bpe_core)

# CLI Tool
add_executable(bpe_cli cli/main.cpp)
target_link_libraries(bpe_cli PRIVATE bpe_core)

# Tests
add_executable(bpe_tests tests/unit_tests.cpp)
target_link_libraries(bpe_tests PRIVATE bpe_core)