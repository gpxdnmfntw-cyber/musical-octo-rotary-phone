# Distributed under the OSI-approved BSD 3-Clause License.  See accompanying
# file Copyright.txt or https://cmake.org/licensing for details.

cmake_minimum_required(VERSION 3.5)

file(MAKE_DIRECTORY
  "/tmp/fix98/build/_deps/sundials-src"
  "/tmp/fix98/build/_deps/sundials-build"
  "/tmp/fix98/build/_deps/sundials-subbuild/sundials-populate-prefix"
  "/tmp/fix98/build/_deps/sundials-subbuild/sundials-populate-prefix/tmp"
  "/tmp/fix98/build/_deps/sundials-subbuild/sundials-populate-prefix/src/sundials-populate-stamp"
  "/tmp/fix98/build/_deps/sundials-subbuild/sundials-populate-prefix/src"
  "/tmp/fix98/build/_deps/sundials-subbuild/sundials-populate-prefix/src/sundials-populate-stamp"
)

set(configSubDirs )
foreach(subDir IN LISTS configSubDirs)
    file(MAKE_DIRECTORY "/tmp/fix98/build/_deps/sundials-subbuild/sundials-populate-prefix/src/sundials-populate-stamp/${subDir}")
endforeach()
if(cfgdir)
  file(MAKE_DIRECTORY "/tmp/fix98/build/_deps/sundials-subbuild/sundials-populate-prefix/src/sundials-populate-stamp${cfgdir}") # cfgdir has leading slash
endif()
