# Tests of the junction and volume-node coupling (WP-JCT, issue #87).
stdg_add_test(test_jct_kernels SOURCES test_jct_kernels.cpp LIBS stdg_solver_dense LABELS jct)

if(TARGET stdg::sundials AND TARGET stdg::precond_kinsol)
  foreach(t IN ITEMS test_jct_network test_jct_wellbalanced test_jct_split test_jct_kinsol test_jct_apr1400)
    stdg_add_test(${t} SOURCES ${t}.cpp LIBS stdg::dg stdg_net stdg::precond_kinsol LABELS jct)
    target_compile_definitions(${t} PRIVATE STDG_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  endforeach()
endif()
