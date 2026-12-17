stdg_add_test(test_precond_line SOURCES test_precond_line.cpp LIBS stdg::precond LABELS precond)
stdg_add_test(test_precond_network SOURCES test_precond_network.cpp LIBS stdg::precond
              LABELS precond)
stdg_add_test(test_precond_scaling SOURCES test_precond_scaling.cpp LIBS stdg::precond
              LABELS precond)
stdg_add_test(test_precond_lowmach SOURCES test_precond_lowmach.cpp LIBS stdg::precond
              LABELS precond)
if(TARGET stdg::precond_kinsol)
  stdg_add_test(test_precond_kinsol SOURCES test_precond_kinsol.cpp LIBS stdg::precond_kinsol
                LABELS precond)
endif()
