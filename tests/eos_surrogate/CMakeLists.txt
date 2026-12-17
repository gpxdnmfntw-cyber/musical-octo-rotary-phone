# EOS-surrogate verification suite (WP L2-V, issue #51). Header-only suite; the tests below run it
# on the IF97 reference "surrogate", on a Chebyshev patch fixture with negative controls, and the
# D35 pressurizer measurement on the shipped tables of L2-A (data/eos, format v1).
# A new surrogate (L2-B/L2-C) adds a test that instantiates stdg::eos::verify::run_suite.
#
# Release verification values (D30, ADR 0030 §1.3). The tables of IAPWS R7-97(2012) are not in the
# repository: the release states no redistribution terms. They are extracted into the build tree
# from the official PDF, whose SHA-256 is pinned in tools/eos_verify/extract_release_values.py:
#   -DSTDG_IAPWS_R7_97_PDF=/path/to/IF97-Rev.pdf   (or the environment variable of the same name)
# Without it the release.* checks are skipped and the reports say so.
set(STDG_IAPWS_R7_97_PDF "$ENV{STDG_IAPWS_R7_97_PDF}" CACHE FILEPATH
    "Official IAPWS R7-97(2012) PDF (IF97-Rev); enables the release.* checks of the EOS verification suite")
set(STDG_EOS_VERIFY_DATA "${CMAKE_CURRENT_BINARY_DIR}/release")
set(_eos_verify_fixture "")
if(STDG_IAPWS_R7_97_PDF)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  find_program(STDG_PDFTOTEXT pdftotext)
  if(Python3_Interpreter_FOUND AND STDG_PDFTOTEXT AND EXISTS "${STDG_IAPWS_R7_97_PDF}")
    add_test(NAME eos_verify_release_extract
             COMMAND ${Python3_EXECUTABLE} -I ${PROJECT_SOURCE_DIR}/tools/eos_verify/extract_release_values.py
                     --pdf ${STDG_IAPWS_R7_97_PDF} --out ${STDG_EOS_VERIFY_DATA} --require-pinned)
    set_tests_properties(eos_verify_release_extract PROPERTIES FIXTURES_SETUP eos_release LABELS "eos;eos_verify")
    set(_eos_verify_fixture eos_release)
  else()
    message(WARNING "STDG_IAPWS_R7_97_PDF is set but python3, pdftotext or the file is missing: release.* checks skipped")
  endif()
endif()

foreach(_t test_eos_surrogate_if97 test_eos_surrogate_fixture)
  stdg_add_test(${_t} SOURCES ${_t}.cpp LIBS stdg_if97 LABELS eos eos_verify)
  target_compile_definitions(${_t} PRIVATE STDG_EOS_VERIFY_DATA="${STDG_EOS_VERIFY_DATA}")
  target_include_directories(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(_eos_verify_fixture)
    set_tests_properties(${_t} PROPERTIES FIXTURES_REQUIRED ${_eos_verify_fixture})
  endif()
endforeach()
# The IF97 reference run is dominated by the certificate (cells x IF97 inversion), about 350 s:
# headroom, and the label `slow` so that `ctest -LE slow` stays short.
set_tests_properties(test_eos_surrogate_if97 PROPERTIES TIMEOUT 1800 LABELS "eos;eos_verify;slow")

# D35 pressurizer measurement on the L2-A tables (ADR 0035 §3), through table::evaluate() (D34).
stdg_add_test(test_eos_surrogate_pressurizer SOURCES test_eos_surrogate_pressurizer.cpp LIBS stdg_if97
              LABELS eos eos_verify)
target_compile_definitions(test_eos_surrogate_pressurizer PRIVATE STDG_EOS_TABLE_DIR="${PROJECT_SOURCE_DIR}/data/eos")
