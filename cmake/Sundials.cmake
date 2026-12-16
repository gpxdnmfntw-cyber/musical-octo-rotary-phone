# SUNDIALS (KINSOL) integration. Owner: WP L0-C (issue #2).
#
# Fetches SUNDIALS from GitHub at a pinned release tag and builds only what the
# project needs: KINSOL with the serial N_Vector and the native Krylov solvers
# (SPGMR/SPFGMR), static, double precision, 64-bit indices, no MPI/OpenMP/GPU,
# no external linear algebra, no examples, no SUNDIALS tests.
#
# Exposes: stdg::sundials (INTERFACE target over SUNDIALS::kinsol).
#
# SUNDIALS is compiled with its own flags. Our warning flags (incl. -Werror) are
# attached to target stdg_options only and therefore never reach SUNDIALS
# sources. Its headers are consumed as SYSTEM includes (FetchContent SYSTEM), so
# they cannot trigger warnings in our translation units either.

if(NOT STDG_WITH_SUNDIALS)
  return()
endif()

include(FetchContent)

# Verified with: git ls-remote --tags https://github.com/LLNL/sundials
#   953bb6dba72a9ae5f047670bae23b548d5cbed9d refs/tags/v7.9.0
#   312fc0f3684f27209ca9dc9249d194436eb41a7a refs/tags/v7.9.0^{}
set(STDG_SUNDIALS_TAG "v7.9.0" CACHE STRING "SUNDIALS release tag to fetch")
# Commit the tag must resolve to (verified after the fetch, see below). Set to
# an empty string only together with an intentional tag change.
set(STDG_SUNDIALS_COMMIT "312fc0f3684f27209ca9dc9249d194436eb41a7a" CACHE STRING
    "Expected commit SHA of STDG_SUNDIALS_TAG")
mark_as_advanced(STDG_SUNDIALS_TAG STDG_SUNDIALS_COMMIT)

# SUNDIALS is a C project.
enable_language(C)

function(stdg_fetch_sundials)
  # Options are set as normal variables in this function scope; SUNDIALS'
  # sundials_option() copies a defined variable into its cache entry.
  set(BUILD_STATIC_LIBS ON)
  set(BUILD_SHARED_LIBS OFF)
  set(SUNDIALS_PRECISION "DOUBLE")
  set(SUNDIALS_INDEX_SIZE "64")
  set(SUNDIALS_ENABLE_KINSOL ON)
  foreach(_pkg ARKODE CVODE CVODES IDA IDAS)
    set(SUNDIALS_ENABLE_${_pkg} OFF)
  endforeach()
  # (CALIPER/ADIAK depend on PROFILING and are left unset to avoid warnings.)
  foreach(_tpl MPI OPENMP OPENMP_DEVICE PTHREAD CUDA HIP SYCL LAPACK KLU SUPERLUMT
               SUPERLUDIST HYPRE PETSC TRILINOS RAJA MAGMA GINKGO KOKKOS XBRAID
               ONEMKL FORTRAN PYTHON MONITORING PROFILING)
    set(SUNDIALS_ENABLE_${_tpl} OFF)
  endforeach()
  set(SUNDIALS_ENABLE_C_EXAMPLES OFF)
  set(SUNDIALS_ENABLE_CXX_EXAMPLES OFF)
  set(SUNDIALS_ENABLE_EXAMPLES_INSTALL OFF)
  set(SUNDIALS_TEST_ENABLE_DEV_TESTS OFF)
  set(SUNDIALS_TEST_ENABLE_UNIT_TESTS OFF)
  set(SUNDIALS_TEST_ENABLE_GTEST OFF)
  set(SUNDIALS_ENABLE_BENCHMARKS OFF)
  set(CMAKE_COMPILE_WARNING_AS_ERROR OFF)

  set(_extra "")
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
    # Build only the SUNDIALS targets we link against.
    list(APPEND _extra EXCLUDE_FROM_ALL)
  endif()

  FetchContent_Declare(sundials
    GIT_REPOSITORY https://github.com/LLNL/sundials.git
    GIT_TAG ${STDG_SUNDIALS_TAG}
    GIT_SHALLOW TRUE
    GIT_PROGRESS FALSE
    SYSTEM
    ${_extra})
  FetchContent_MakeAvailable(sundials)

  # Tags can be moved; GIT_SHALLOW needs a tag rather than a SHA, so verify the
  # checked-out commit instead of pinning by SHA.
  if(STDG_SUNDIALS_COMMIT)
    find_package(Git REQUIRED QUIET)
    execute_process(
      COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
      WORKING_DIRECTORY ${sundials_SOURCE_DIR}
      OUTPUT_VARIABLE _head OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0 OR NOT _head STREQUAL STDG_SUNDIALS_COMMIT)
      message(FATAL_ERROR
        "SUNDIALS ${STDG_SUNDIALS_TAG}: checked-out commit '${_head}' does not match the "
        "pinned commit ${STDG_SUNDIALS_COMMIT}. Refusing to build an unverified dependency.")
    endif()
    message(STATUS "stdg: SUNDIALS ${STDG_SUNDIALS_TAG} verified at ${_head}")
  endif()
endfunction()

stdg_fetch_sundials()

if(NOT TARGET SUNDIALS::kinsol)
  message(FATAL_ERROR "SUNDIALS fetch did not provide target SUNDIALS::kinsol")
endif()

# The static KINSOL archive of SUNDIALS 7.x bundles the serial N_Vector, the
# dense/band matrices and all native linear solvers (incl. SPGMR, SPFGMR), and
# links PUBLIC to SUNDIALS::core.
add_library(stdg_sundials INTERFACE)
target_link_libraries(stdg_sundials INTERFACE SUNDIALS::kinsol)
add_library(stdg::sundials ALIAS stdg_sundials)
message(STATUS "stdg: SUNDIALS ${STDG_SUNDIALS_TAG} (KINSOL, serial, double, int64)")
