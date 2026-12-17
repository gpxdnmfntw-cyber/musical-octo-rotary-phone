stdg_add_test(test_if97_verification SOURCES test_if97_verification.cpp LIBS stdg_if97 LABELS eos)
stdg_add_test(test_if97_derivatives SOURCES test_if97_derivatives.cpp LIBS stdg_if97 LABELS eos)
stdg_add_test(test_if97_reference SOURCES test_if97_reference.cpp LIBS stdg_if97 LABELS eos)
target_compile_definitions(test_if97_reference PRIVATE
  STDG_IF97_REF_CSV="${CMAKE_CURRENT_SOURCE_DIR}/data/if97_iapws_reference.csv")
stdg_add_test(test_if97_inverse SOURCES test_if97_inverse.cpp LIBS stdg_if97 LABELS eos)
stdg_add_test(test_expected SOURCES test_expected.cpp LABELS eos)
stdg_add_test(test_surrogate_a SOURCES test_surrogate_a.cpp LIBS stdg_if97 LABELS eos)
# L1-A concept check: only when the Euler EOS header is present (PR #41).
if(EXISTS ${PROJECT_SOURCE_DIR}/include/stdg/euler/eos.hpp)
  stdg_add_test(test_surrogate_a_euler SOURCES test_surrogate_a_euler.cpp LIBS stdg_if97 LABELS eos)
endif()
stdg_add_test(test_eos_table SOURCES test_eos_table.cpp LABELS eos)
target_compile_definitions(test_eos_table PRIVATE STDG_EOS_TABLE_DIR="${PROJECT_SOURCE_DIR}/data/eos")
# Transport properties (WP-FRIC #85); the (rho, e) adapter uses the Euler friction concept.
stdg_add_test(test_transport SOURCES test_transport.cpp LIBS stdg_if97 LABELS eos)
