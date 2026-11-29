cmake_minimum_required(VERSION 3.16)
project(AprioriOpenMP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # for clangd / VS Code IntelliSense

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Executables go to build/bin so the scripts always find them in the same place.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(APRIORI_NATIVE "Optimise for the CPU of this machine (-march=native)" OFF)
option(APRIORI_BUILD_TESTS "Build the correctness tests" ON)

find_package(OpenMP REQUIRED)

# Everything except main.cpp goes into a library shared by the program and the tests.
add_library(apriori_core STATIC
  src/apriori.cpp
  src/candidate_gen.cpp
  src/counting.cpp
  src/dataset.cpp
  src/trie.cpp
)
target_include_directories(apriori_core PUBLIC src)
target_link_libraries(apriori_core PUBLIC OpenMP::OpenMP_CXX)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(apriori_core PUBLIC -Wall -Wextra -Wpedantic)
  if(APRIORI_NATIVE)
    target_compile_options(apriori_core PUBLIC -march=native)
  endif()
elseif(MSVC)
  # MSVC's default /openmp is OpenMP 2.0, which lacks omp_set_schedule; use the LLVM runtime.
  target_compile_options(apriori_core PUBLIC /W4 /openmp:llvm)
endif()

add_executable(apriori src/main.cpp)
target_link_libraries(apriori PRIVATE apriori_core)

if(APRIORI_BUILD_TESTS)
  enable_testing()
  add_executable(test_apriori tests/test_apriori.cpp)
  target_link_libraries(test_apriori PRIVATE apriori_core)
  add_test(NAME correctness COMMAND test_apriori ${CMAKE_SOURCE_DIR}/data/sample)
endif()
