foreach(t IN ITEMS test_bn_single_phase test_bn_jacobian test_bn_fluctuation test_bn_relaxation test_bn_trace_liquid test_bn_riemann test_bn_three_phase)
  stdg_add_test(${t} SOURCES ${t}.cpp LABELS bn)
endforeach()
# Water surrogate (L2-B candidate A) as a Baer-Nunziato phase; the table fixture needs the IF97 reference.
stdg_add_test(test_bn_surrogate SOURCES test_bn_surrogate.cpp LIBS stdg_if97 LABELS bn)
