# Tests of the steady-state driver (WP-SS, issue #88).
if(TARGET stdg::sundials)
  foreach(t IN ITEMS test_steady_pipe test_steady_loop)
    stdg_add_test(${t} SOURCES ${t}.cpp LIBS stdg::steady LABELS steady)
  endforeach()
endif()

# Steady residual of a pipe network (WP-NSS, issue #168).
if(TARGET stdg::sundials AND TARGET stdg::precond_kinsol)
  stdg_add_test(test_network_steady SOURCES test_network_steady.cpp
                LIBS stdg::steady stdg::dg stdg_net stdg::precond_kinsol LABELS steady jct)
endif()
