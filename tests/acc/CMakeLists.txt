# APR1400 DCD acceptance checker and target data (WP-ACC, issue #84).
# Python, standard library only. Files: app/apr1400/validation/{targets.json,acceptance.py,consistency.py}.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  # Target file against steady-state.md, unit round trips, the D21 rule, synthetic results.
  add_test(NAME acc_targets_and_checker
           COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/test_acceptance.py)
  # Section 3 of steady-state.md recomputed with the repository's reference IF97.
  add_test(NAME acc_if97_consistency
           COMMAND ${Python3_EXECUTABLE} -I ${PROJECT_SOURCE_DIR}/app/apr1400/validation/consistency.py
                   $<TARGET_FILE:if97_eval>)
  set_tests_properties(acc_targets_and_checker acc_if97_consistency PROPERTIES LABELS acc TIMEOUT 300)
else()
  message(STATUS "Python3 not found: acceptance checker tests (acc_*) disabled")
endif()
