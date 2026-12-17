cmake_minimum_required(VERSION 3.25)
project(stdg VERSION 0.0.1 LANGUAGES CXX)

# Space-time Chebyshev DG system code for area-averaged n-phase Baer-Nunziato flow.
# Ownership: lead. Work packages add code under include/stdg/<module>, src/<module>,
# tests/<module>; they register targets via the helper functions below.

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(STDG_WERROR "Treat warnings as errors" ON)
option(STDG_WITH_SUNDIALS "Build components that need SUNDIALS (KINSOL)" ON)
option(STDG_BUILD_TESTS "Build tests" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

add_library(stdg_options INTERFACE)
target_compile_options(stdg_options INTERFACE
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
  -Wnon-virtual-dtor -Wold-style-cast -Wcast-align -Woverloaded-virtual
  $<$<BOOL:${STDG_WERROR}>:-Werror>)

# Header-only core library (templates). Compiled modules link to it.
add_library(stdg INTERFACE)
target_include_directories(stdg INTERFACE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(stdg INTERFACE stdg_options)

# SUNDIALS integration (owned by WP L0-C). Must define target stdg::sundials
# (KINSOL + serial N_Vector) when STDG_WITH_SUNDIALS is ON.
include(${PROJECT_SOURCE_DIR}/cmake/Sundials.cmake OPTIONAL)

# Compiled modules: each src/<module>/CMakeLists.txt is picked up automatically.
file(GLOB _stdg_src_dirs LIST_DIRECTORIES true ${PROJECT_SOURCE_DIR}/src/*)
foreach(_d IN LISTS _stdg_src_dirs)
  if(IS_DIRECTORY ${_d} AND EXISTS ${_d}/CMakeLists.txt)
    add_subdirectory(${_d})
  endif()
endforeach()

# Benchmark harnesses (WP L2-BM; WP-PERF; WP-CLOS).
add_subdirectory(${PROJECT_SOURCE_DIR}/benchmarks/eos)
add_subdirectory(${PROJECT_SOURCE_DIR}/benchmarks/perf)
add_subdirectory(${PROJECT_SOURCE_DIR}/benchmarks/closures)

if(STDG_BUILD_TESTS)
  enable_testing()
  # stdg_add_test(<name> SOURCES <files...> [LIBS <targets...>] [LABELS <labels...>])
  # Every test carries the name of its tests/<dir> as a label (ctest -L <dir>), plus LABELS.
  # The label `slow` marks a test that takes more than 60 s with either compiler: the fast
  # tier of tools/ci/local_ci.sh leaves it out and the merge tier runs it when its inputs
  # changed (PLAN.md D42, ADR 0042 section 3).
  function(stdg_add_test name)
    cmake_parse_arguments(T "" "" "SOURCES;LIBS;LABELS" ${ARGN})
    add_executable(${name} ${T_SOURCES})
    target_link_libraries(${name} PRIVATE stdg ${T_LIBS})
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/tests)
    add_test(NAME ${name} COMMAND ${name})
    get_filename_component(_stdg_dir ${CMAKE_CURRENT_SOURCE_DIR} NAME)
    list(APPEND T_LABELS ${_stdg_dir})
    list(REMOVE_DUPLICATES T_LABELS)
    set_tests_properties(${name} PROPERTIES LABELS "${T_LABELS}")
  endfunction()

  file(GLOB _stdg_test_dirs LIST_DIRECTORIES true ${PROJECT_SOURCE_DIR}/tests/*)
  foreach(_d IN LISTS _stdg_test_dirs)
    if(IS_DIRECTORY ${_d} AND EXISTS ${_d}/CMakeLists.txt)
      add_subdirectory(${_d})
    endif()
  endforeach()
endif()
