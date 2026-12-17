# WP-PERF benchmark harness (issue #154, ADR 0052 §8). Reports unit costs and slab costs; it is
# not a test and never fails on a number (D42). Run by the workflow perf.yml, never by CTest.
if(TARGET stdg::sundials)
  add_executable(bench_perf ${CMAKE_CURRENT_SOURCE_DIR}/bench_perf.cpp)
  target_link_libraries(bench_perf PRIVATE stdg stdg::dg)
  target_include_directories(bench_perf PRIVATE ${PROJECT_SOURCE_DIR}/tests ${PROJECT_SOURCE_DIR}/tests/bn
                                                 ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# The APR1400 primary network through jct::NetworkStepper (WP-JCT).
if(TARGET stdg::sundials AND TARGET stdg::precond_kinsol)
  add_executable(bench_perf_network ${CMAKE_CURRENT_SOURCE_DIR}/bench_perf_network.cpp)
  target_link_libraries(bench_perf_network PRIVATE stdg stdg::dg stdg_net stdg::precond_kinsol)
  target_include_directories(bench_perf_network PRIVATE ${PROJECT_SOURCE_DIR}/tests ${PROJECT_SOURCE_DIR}/tests/jct
                                                         ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(bench_perf_network PRIVATE STDG_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
endif()
