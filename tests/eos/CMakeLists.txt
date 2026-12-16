stdg_add_test(test_if97_verification SOURCES test_if97_verification.cpp LIBS stdg_if97 LABELS eos)
stdg_add_test(test_if97_derivatives SOURCES test_if97_derivatives.cpp LIBS stdg_if97 LABELS eos)
stdg_add_test(test_if97_reference SOURCES test_if97_reference.cpp LIBS stdg_if97 LABELS eos)
target_compile_definitions(test_if97_reference PRIVATE
  STDG_IF97_REF_CSV="${CMAKE_CURRENT_SOURCE_DIR}/data/if97_iapws_reference.csv")
stdg_add_test(test_if97_inverse SOURCES test_if97_inverse.cpp LIBS stdg_if97 LABELS eos)
stdg_add_test(test_expected SOURCES test_expected.cpp LABELS eos)

# Runtime EOS candidate (B), f(rho, T) (WP L2-C). Test tables are fitted to the IF97
# reference at start-up (tests/eos/surrogate_b_test_tables.hpp).
stdg_add_test(test_surrogate_b_if97 SOURCES test_surrogate_b_if97.cpp LIBS stdg_if97 LABELS eos)
stdg_add_test(test_surrogate_b_derivatives SOURCES test_surrogate_b_derivatives.cpp LIBS stdg_if97 LABELS eos)
stdg_add_test(test_surrogate_b_inversion SOURCES test_surrogate_b_inversion.cpp LIBS stdg_if97 LABELS eos)
# Measurements (prints); asserts only that the two formulations agree.
stdg_add_test(bench_surrogate_b SOURCES bench_surrogate_b.cpp LIBS stdg_if97 LABELS "eos;bench")
