# Solver module (WP L0-C): dense block LU (no third-party dependency) and the
# KINSOL wrapper (requires stdg::sundials from cmake/Sundials.cmake).

add_library(stdg_solver_dense STATIC dense_lu.cpp block_jacobi.cpp)
add_library(stdg::solver_dense ALIAS stdg_solver_dense)
target_link_libraries(stdg_solver_dense PUBLIC stdg)
