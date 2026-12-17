# Tests of the two-phase closures (WP-CLOS, issue #92). Header-only module; the IF97 pair and
# the reference states need stdg_if97.
foreach(t IN ITEMS test_closures_reference test_closures_sg test_closures_jacobian test_closures_smoothness)
  stdg_add_test(${t} SOURCES ${t}.cpp LIBS stdg_if97 LABELS closures)
endforeach()
