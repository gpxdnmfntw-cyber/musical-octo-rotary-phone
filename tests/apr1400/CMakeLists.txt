# APR1400 gate M1 (WP-S1, issue #89): the driver of app/apr1400/m1 as a library and an
# executable, and its tests. The driver needs the steady-state driver (KINSOL) and the
# network junctions (WP-JCT).
if(TARGET stdg::steady AND TARGET stdg::precond_kinsol AND TARGET stdg::pump)
  add_library(stdg_apr1400_m1 STATIC ${PROJECT_SOURCE_DIR}/app/apr1400/m1/m1.cpp
                                     ${PROJECT_SOURCE_DIR}/app/apr1400/m1/walls.cpp
                                     ${PROJECT_SOURCE_DIR}/app/apr1400/m1/model.cpp)
  target_include_directories(stdg_apr1400_m1 PUBLIC ${PROJECT_SOURCE_DIR}/app/apr1400/m1)
  target_link_libraries(stdg_apr1400_m1 PUBLIC stdg stdg_net stdg_if97 stdg::dg stdg::precond_kinsol stdg::steady
                                               stdg::pump)
  add_executable(apr1400_m1 ${PROJECT_SOURCE_DIR}/app/apr1400/m1/main.cpp)
  target_link_libraries(apr1400_m1 PRIVATE stdg_apr1400_m1)
  add_executable(apr1400_m1_probe ${PROJECT_SOURCE_DIR}/app/apr1400/m1/probe.cpp)
  target_link_libraries(apr1400_m1_probe PRIVATE stdg_apr1400_m1)

  stdg_add_test(test_apr1400_m1 SOURCES test_apr1400_m1.cpp LIBS stdg_apr1400_m1 LABELS apr1400)
  target_compile_definitions(test_apr1400_m1 PRIVATE STDG_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  # The walls in their steady limit (ADR 0069): core heat rate, tube-wall series, stand-alone
  # rod and wall solves on a stated trial state.
  stdg_add_test(test_apr1400_m1_walls SOURCES test_apr1400_m1_walls.cpp LIBS stdg_apr1400_m1 LABELS apr1400)

  # The M1 case. test_apr1400_m1_gate runs the driver, writes the results file to the build
  # directory and asserts the D24 certificate (WP-SS); test_apr1400_m1_checker runs the WP-ACC
  # checker (PR #111) on that file for gate M1 and asserts exit status 0. Both are skipped
  # without the user's pump table (exit 77, as test_pump_inac; ADR 0072 s6).
  set(STDG_PUMP_INAC_FILE "" CACHE FILEPATH
      "User-supplied transcription of the INAC 2015 homologous tables (data/pump/README.md)")
  find_package(Python3 COMPONENTS Interpreter QUIET)
  set(_m1_python python3)
  if(Python3_FOUND)
    set(_m1_python ${Python3_EXECUTABLE})
  endif()
  set(_m1_results ${CMAKE_CURRENT_BINARY_DIR}/m1_results.json)
  add_executable(test_apr1400_m1_gate test_apr1400_m1_gate.cpp)
  target_link_libraries(test_apr1400_m1_gate PRIVATE stdg stdg_apr1400_m1)
  target_include_directories(test_apr1400_m1_gate PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  target_compile_definitions(test_apr1400_m1_gate PRIVATE STDG_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
                             STDG_M1_RESULTS="${_m1_results}" STDG_PUMP_INAC_FILE="${STDG_PUMP_INAC_FILE}"
                             STDG_PYTHON="${_m1_python}")

  # Strict expected-failure marker of ADR 0072 (issue #89; ADR 0040 s2), one line: the flag
  # makes each test fail if and only if the driver's component inventory is incomplete (for
  # the checker test also: acceptance.py not in the tree), so the marker never hides a failed
  # solve. It waits for P1 (#166), P2 (#167), P3 (#168) and P6 (#125, the L2 gate) of
  # ADR 0068 and for PR #111. Remove this line when the inventory is complete; M1 does not
  # close while it exists (ADR 0072 s7).
  set(_m1_marker --marker-adr0072)

  add_test(NAME test_apr1400_m1_gate COMMAND test_apr1400_m1_gate ${_m1_marker})
  add_test(NAME test_apr1400_m1_checker COMMAND test_apr1400_m1_gate --checker ${_m1_marker})
  set_tests_properties(test_apr1400_m1_gate PROPERTIES LABELS "apr1400;slow" SKIP_RETURN_CODE 77
                       FIXTURES_SETUP apr1400_m1_results)
  set_tests_properties(test_apr1400_m1_checker PROPERTIES LABELS "apr1400;slow" SKIP_RETURN_CODE 77
                       FIXTURES_REQUIRED apr1400_m1_results)
  if(_m1_marker)
    set_tests_properties(test_apr1400_m1_gate test_apr1400_m1_checker PROPERTIES WILL_FAIL TRUE)
  endif()
endif()
