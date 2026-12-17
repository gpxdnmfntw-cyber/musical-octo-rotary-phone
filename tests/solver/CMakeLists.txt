stdg_add_test(test_dense_lu SOURCES test_dense_lu.cpp LIBS stdg::solver_dense LABELS solver)
stdg_add_test(test_solver_scaling SOURCES test_solver_scaling.cpp LABELS solver)

if(TARGET stdg::solver)
  stdg_add_test(test_kinsol_basic SOURCES test_kinsol_basic.cpp LIBS stdg::solver LABELS solver)
  stdg_add_test(test_kinsol_bratu SOURCES test_kinsol_bratu.cpp LIBS stdg::solver LABELS solver)
  stdg_add_test(test_kinsol_constraints SOURCES test_kinsol_constraints.cpp LIBS stdg::solver
                LABELS solver)
  stdg_add_test(test_kinsol_anderson SOURCES test_kinsol_anderson.cpp LIBS stdg::solver
                LABELS solver)
  stdg_add_test(test_kinsol_robustness SOURCES test_kinsol_robustness.cpp LIBS stdg::solver
                LABELS solver)
  stdg_add_test(test_kinsol_globalization SOURCES test_kinsol_globalization.cpp LIBS stdg::solver
                LABELS solver)
  stdg_add_test(test_kinsol_d17 SOURCES test_kinsol_d17.cpp LIBS stdg::solver LABELS solver)
  stdg_add_test(test_kinsol_reuse SOURCES test_kinsol_reuse.cpp LIBS stdg::solver LABELS solver)
  stdg_add_test(test_kinsol_step_tolerance SOURCES test_kinsol_step_tolerance.cpp LIBS stdg::solver
                LABELS solver)
endif()
