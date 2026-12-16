# Install script for directory: /tmp/fix98/build/_deps/sundials-src/src/sundials

# Set the install prefix
if(NOT DEFINED CMAKE_INSTALL_PREFIX)
  set(CMAKE_INSTALL_PREFIX "/usr/local")
endif()
string(REGEX REPLACE "/$" "" CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")

# Set the install configuration name.
if(NOT DEFINED CMAKE_INSTALL_CONFIG_NAME)
  if(BUILD_TYPE)
    string(REGEX REPLACE "^[^A-Za-z0-9_]+" ""
           CMAKE_INSTALL_CONFIG_NAME "${BUILD_TYPE}")
  else()
    set(CMAKE_INSTALL_CONFIG_NAME "Release")
  endif()
  message(STATUS "Install configuration: \"${CMAKE_INSTALL_CONFIG_NAME}\"")
endif()

# Set the component getting installed.
if(NOT CMAKE_INSTALL_COMPONENT)
  if(COMPONENT)
    message(STATUS "Install component: \"${COMPONENT}\"")
    set(CMAKE_INSTALL_COMPONENT "${COMPONENT}")
  else()
    set(CMAKE_INSTALL_COMPONENT)
  endif()
endif()

# Install shared libraries without execute permission?
if(NOT DEFINED CMAKE_INSTALL_SO_NO_EXE)
  set(CMAKE_INSTALL_SO_NO_EXE "1")
endif()

# Is this installation the result of a crosscompile?
if(NOT DEFINED CMAKE_CROSSCOMPILING)
  set(CMAKE_CROSSCOMPILING "FALSE")
endif()

# Set default install directory permissions.
if(NOT DEFINED CMAKE_OBJDUMP)
  set(CMAKE_OBJDUMP "/usr/bin/objdump")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  MESSAGE("
Install shared components
")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE STATIC_LIBRARY FILES "/tmp/fix98/build/_deps/sundials-build/src/sundials/libsundials_core.a")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include/sundials" TYPE FILE FILES
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_adaptcontroller.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_adaptcontroller.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_adjointcheckpointscheme.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_adjointcheckpointscheme.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_adjointstepper.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_adjointstepper.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_band.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_base.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_classview.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_context.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_context.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_convertibleto.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_core.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_core.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_dense.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_direct.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_domeigestimator.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_domeigestimator.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_errors.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_futils.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_iterative.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_linearsolver.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_linearsolver.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_logger.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_logger.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_math.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_matrix.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_matrix.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_memory.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_memory.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_mpi_types.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_nonlinearsolver.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_nonlinearsolver.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_nvector.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_nvector.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_profiler.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_profiler.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_stepper.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_stepper.hpp"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_types_deprecated.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_types.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/sundials_version.h"
    )
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include/sundials/priv" TYPE FILE FILES
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/priv/sundials_context_impl.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/priv/sundials_errors_impl.h"
    "/tmp/fix98/build/_deps/sundials-src/include/sundials/priv/sundials_logger_macros.h"
    )
endif()

