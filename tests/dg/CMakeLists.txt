# Tests of the space-time DG module (WP L0-D).
stdg_add_test(test_dg_operators SOURCES test_dg_operators.cpp LABELS dg)

if(TARGET stdg::sundials)
  stdg_add_test(test_dg_jacobian SOURCES test_dg_jacobian.cpp LIBS stdg::dg LABELS dg)
  stdg_add_test(test_dg_advection SOURCES test_dg_advection.cpp LIBS stdg::dg LABELS dg)
  stdg_add_test(test_dg_burgers SOURCES test_dg_burgers.cpp LIBS stdg::dg LABELS dg)
  stdg_add_test(test_dg_solver SOURCES test_dg_solver.cpp LIBS stdg::dg LABELS dg)
  stdg_add_test(test_dg_theory SOURCES test_dg_theory.cpp LIBS stdg::dg LABELS dg)
  stdg_add_test(test_dg_subcell SOURCES test_dg_subcell.cpp LIBS stdg::dg LABELS dg)

  # Systems slab (WP L1-B).
  foreach(t IN ITEMS test_dg_system_jacobian test_dg_system_euler test_dg_system_acoustics
                    test_dg_system_nonlinear test_dg_system_boundary test_dg_linearization
                    test_dg_system_first_slab)
    stdg_add_test(${t} SOURCES ${t}.cpp LIBS stdg::dg stdg_geom LABELS dg)
  endforeach()

  # Verification study (tables of docs/dg.md); not run by CTest.
  add_executable(dg_study dg_study.cpp)
  target_link_libraries(dg_study PRIVATE stdg stdg::dg)
  target_include_directories(dg_study PRIVATE ${PROJECT_SOURCE_DIR}/tests)
endif()
