foreach(t IN ITEMS test_bn_single_phase test_bn_jacobian test_bn_fluctuation test_bn_relaxation test_bn_trace_liquid test_bn_riemann test_bn_three_phase
               test_bn_rounding)
  stdg_add_test(${t} SOURCES ${t}.cpp LABELS bn)
endforeach()
# Water surrogate (L2-B candidate A) as a Baer-Nunziato phase; the table fixture needs the IF97 reference.
stdg_add_test(test_bn_surrogate SOURCES test_bn_surrogate.cpp LIBS stdg_if97 LABELS bn)
# bn::law in the space-time DG slab of WP L1-B (SystemSlab, KINSOL).
if(TARGET stdg::sundials)
  stdg_add_test(test_bn_system_slab SOURCES test_bn_system_slab.cpp LIBS stdg::dg LABELS bn)
  # WP-L3 gate tests (issue #91, docs/gates/L3.md): BN in the slab with relaxation, the subcell
  # fallback (PAD) and the status channel.
  foreach(t IN ITEMS test_l3_subcell test_l3_balance)
    stdg_add_test(${t} SOURCES ${t}.cpp LIBS stdg::dg LABELS bn l3)
  endforeach()
  # more than 60 s (CONTRIBUTING.md): relaxation about 1 min, convergence and Riemann 3-4 min
  foreach(t IN ITEMS test_l3_relaxation test_l3_convergence test_l3_riemann)
    stdg_add_test(${t} SOURCES ${t}.cpp LIBS stdg::dg LABELS bn l3 slow)
  endforeach()
endif()
