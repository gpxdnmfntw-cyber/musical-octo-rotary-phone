# Point kinetics, decay heat and poisoning (WP L2b-PK, #57). The slab and the driver are
# header-only templates in include/stdg/kinetics; the data reader, model set-up and step-guard
# numerics are compiled here (standard library + stdg::solver_dense only).
add_library(stdg_kinetics STATIC decay_heat_data.cpp model.cpp step_guard.cpp)
add_library(stdg::kinetics ALIAS stdg_kinetics)
target_link_libraries(stdg_kinetics PUBLIC stdg stdg_solver_dense)

if(TARGET stdg::sundials)  # stdg::solver (src/solver) is defined later in the glob order
  # Standalone driver (march over slabs with KINSOL).
  add_executable(stdg_pke pke_driver.cpp)
  target_link_libraries(stdg_pke PRIVATE stdg_kinetics stdg::solver)
endif()
