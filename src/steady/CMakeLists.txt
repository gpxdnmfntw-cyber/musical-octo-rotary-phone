# Direct two-sided enclosure of the extreme singular values (WP-SS, SS-RANK, issue #189,
# ADR 0089): Householder bidiagonalization and Sturm-count bisection, std C++ only.
add_library(stdg_rank STATIC rank_svd.cpp)
add_library(stdg::rank ALIAS stdg_rank)
target_link_libraries(stdg_rank PUBLIC stdg)

# Steady-state driver (WP-SS, issue #88): PTC to the steady root, the D24 certificate, staged
# calibration (T8 Alg. 8.7), rank check, evidence file. Needs KINSOL.
if(TARGET stdg::sundials)
  add_library(stdg_steady STATIC driver.cpp evidence.cpp)
  add_library(stdg::steady ALIAS stdg_steady)
  target_link_libraries(stdg_steady PUBLIC stdg stdg::solver stdg::rank stdg_precond stdg_dg)
endif()
