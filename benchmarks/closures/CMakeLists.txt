# Cost of the two-phase closures (WP-CLOS, issue #92; ruling of D52 on #92 item 4, ADR 0074 §5):
# time per call of closures::evaluate and per derivative evaluation. Always built with the rest
# of the tree; run by hand (not a test).
add_executable(bench_closures ${CMAKE_CURRENT_SOURCE_DIR}/bench_closures.cpp)
target_link_libraries(bench_closures PRIVATE stdg stdg_if97)
