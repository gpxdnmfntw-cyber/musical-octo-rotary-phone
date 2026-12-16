# EOS-surrogate verification suite (WP L2-V, issue #51). Header-only suite; the tests below run it
# on the IF97 reference "surrogate" and on a Chebyshev patch fixture with negative controls.
# A new surrogate (L2-B/L2-C) adds a test that instantiates stdg::eos::verify::run_suite.
set(STDG_EOS_VERIFY_DATA "${CMAKE_CURRENT_SOURCE_DIR}/data")
stdg_add_test(test_eos_surrogate_if97 SOURCES test_eos_surrogate_if97.cpp LIBS stdg_if97 LABELS eos eos_verify)
target_compile_definitions(test_eos_surrogate_if97 PRIVATE STDG_EOS_VERIFY_DATA="${STDG_EOS_VERIFY_DATA}")
target_include_directories(test_eos_surrogate_if97 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
stdg_add_test(test_eos_surrogate_fixture SOURCES test_eos_surrogate_fixture.cpp LIBS stdg_if97 LABELS eos eos_verify)
target_compile_definitions(test_eos_surrogate_fixture PRIVATE STDG_EOS_VERIFY_DATA="${STDG_EOS_VERIFY_DATA}")
target_include_directories(test_eos_surrogate_fixture PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# the IF97 reference run is dominated by the certificate (cells x IF97 inversion): give it headroom
set_tests_properties(test_eos_surrogate_if97 PROPERTIES TIMEOUT 1800)
