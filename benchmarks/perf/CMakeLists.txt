# WP-PERF benchmark harness (issue #154, ADR 0052 §8). Reports unit costs and slab costs; it is
# not a test and never fails on a number (D42). Run by the workflow perf.yml, never by CTest.
if(TARGET stdg::sundials)
  add_executable(bench_perf ${CMAKE_CURRENT_SOURCE_DIR}/bench_perf.cpp)
  target_link_libraries(bench_perf PRIVATE stdg stdg::dg)
  target_include_directories(bench_perf PRIVATE ${PROJECT_SOURCE_DIR}/tests ${PROJECT_SOURCE_DIR}/tests/bn
                                                 ${CMAKE_CURRENT_SOURCE_DIR})
endif()
