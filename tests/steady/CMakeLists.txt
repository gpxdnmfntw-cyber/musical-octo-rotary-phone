# Tests of the steady-state driver (WP-SS, issue #88).
if(TARGET stdg::sundials)
  foreach(t IN ITEMS test_steady_pipe test_steady_loop)
    stdg_add_test(${t} SOURCES ${t}.cpp LIBS stdg::steady LABELS steady)
  endforeach()
endif()
