# Steady-state driver (WP-SS, issue #88): PTC to the steady root, the D24 certificate, staged
# calibration (T8 Alg. 8.7), rank check, evidence file. Needs KINSOL.
if(TARGET stdg::sundials)
  add_library(stdg_steady STATIC driver.cpp evidence.cpp)
  add_library(stdg::steady ALIAS stdg_steady)
  target_link_libraries(stdg_steady PUBLIC stdg stdg::solver stdg_precond stdg_dg)
endif()
