# EOS benchmark harness (WP L2-BM, issue #53; protocol docs/eos/benchmark-protocol.md).
# Needs the L1-A EOS concept (include/stdg/euler/eos.hpp, WP L1-A) and the KINSOL wrapper
# (stdg::solver). Skipped until both are on the branch, so that the harness never breaks
# a build that does not have them.
if(EXISTS ${PROJECT_SOURCE_DIR}/include/stdg/euler/eos.hpp AND TARGET stdg::solver)
  add_executable(bench_eos ${CMAKE_CURRENT_SOURCE_DIR}/bench_eos.cpp)
  target_link_libraries(bench_eos PRIVATE stdg stdg_if97 stdg::solver)
endif()
