# Tests of the steady-state driver (WP-SS, issue #88).
if(TARGET stdg::sundials)
  foreach(t IN ITEMS test_steady_pipe test_steady_loop)
    stdg_add_test(${t} SOURCES ${t}.cpp LIBS stdg::steady LABELS steady)
  endforeach()
  # Direct two-sided singular-value enclosure (SS-RANK, #189; ADR 0089), against jacobi_svd.
  stdg_add_test(test_rank_svd SOURCES test_rank_svd.cpp LIBS stdg::steady LABELS steady)
endif()

# Steady residual of a pipe network (WP-NSS, issue #168).
if(TARGET stdg::sundials AND TARGET stdg::precond_kinsol)
  stdg_add_test(test_network_steady SOURCES test_network_steady.cpp
                LIBS stdg::steady stdg::dg stdg_net stdg::precond_kinsol LABELS steady jct)
endif()

# The network steady residual with the pipe sources of P1 (#179; ADR 0084 §2, ADR 0085 §4).
if(TARGET stdg::sundials AND TARGET stdg::precond_kinsol)
  stdg_add_test(test_network_loop SOURCES test_network_loop.cpp
                LIBS stdg::steady stdg::dg stdg_net stdg::precond_kinsol LABELS steady jct)
endif()
