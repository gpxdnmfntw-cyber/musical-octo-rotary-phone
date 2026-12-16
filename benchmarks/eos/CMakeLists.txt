# EOS benchmark harness (WP L2-BM, issue #53; protocol docs/eos/benchmark-protocol.md).
# Needs the L1-A EOS concept (include/stdg/euler/eos.hpp) and the KINSOL wrapper (stdg::solver,
# present whenever SUNDIALS is enabled). Always built with the rest of the tree.
add_executable(bench_eos ${CMAKE_CURRENT_SOURCE_DIR}/bench_eos.cpp)
target_link_libraries(bench_eos PRIVATE stdg stdg_if97 stdg::solver)
