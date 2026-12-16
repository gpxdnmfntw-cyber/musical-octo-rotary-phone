# Space-time DG module (WP L0-D). Header-only element kernels (include/stdg/dg) plus the
# slab-system assembly, which needs the KINSOL wrapper.

# stdg::solver is defined in src/solver, which is configured after src/dg (glob order);
# it exists whenever stdg::sundials does.
if(TARGET stdg::sundials)
  add_library(stdg_dg STATIC slab_system.cpp block_tridiagonal.cpp)
  add_library(stdg::dg ALIAS stdg_dg)
  target_link_libraries(stdg_dg PUBLIC stdg stdg::solver)
endif()
