foreach(t IN ITEMS test_bn_single_phase test_bn_jacobian test_bn_fluctuation test_bn_relaxation)
  stdg_add_test(${t} SOURCES ${t}.cpp LABELS bn)
endforeach()
