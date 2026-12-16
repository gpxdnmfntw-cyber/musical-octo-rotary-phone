# Solver module (WP L0-C): dense block LU (no third-party dependency) and the
# KINSOL wrapper (requires stdg::sundials from cmake/Sundials.cmake).

add_library(stdg_solver_dense STATIC dense_lu.cpp block_jacobi.cpp)
add_library(stdg::solver_dense ALIAS stdg_solver_dense)
target_link_libraries(stdg_solver_dense PUBLIC stdg)

if(TARGET stdg::sundials)
  add_library(stdg_solver STATIC context.cpp vector.cpp kinsol_solver.cpp)
  add_library(stdg::solver ALIAS stdg_solver)
  target_link_libraries(stdg_solver PUBLIC stdg stdg_solver_dense stdg::sundials)
endif()
