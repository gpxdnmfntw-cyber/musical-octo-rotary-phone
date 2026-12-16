# Preconditioners for slab Jacobians (WP L1-E): block-tridiagonal line solve with low-rank
# couplings, network Schur complement, scaling, Jacobian reuse. No SUNDIALS dependency; the
# KINSOL glue (network_preconditioner.cpp) is built only with SUNDIALS.

add_library(stdg_precond STATIC low_rank.cpp block_line.cpp network.cpp reuse.cpp slab_scaling.cpp)
add_library(stdg::precond ALIAS stdg_precond)
target_link_libraries(stdg_precond PUBLIC stdg stdg_solver_dense)

# stdg::sundials is defined before the module directories are added (src/solver comes later
# in glob order), so test it rather than stdg::solver.
if(TARGET stdg::sundials)
  add_library(stdg_precond_kinsol STATIC network_preconditioner.cpp)
  add_library(stdg::precond_kinsol ALIAS stdg_precond_kinsol)
  target_link_libraries(stdg_precond_kinsol PUBLIC stdg_precond stdg_solver)
endif()
