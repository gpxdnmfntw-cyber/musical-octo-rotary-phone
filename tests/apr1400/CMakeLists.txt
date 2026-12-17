# APR1400 gate M1 (WP-S1, issue #89): the driver of app/apr1400/m1 as a library and an
# executable, and its tests. The driver needs the steady-state driver (KINSOL) and the
# network junctions (WP-JCT).
if(TARGET stdg::steady AND TARGET stdg::precond_kinsol AND TARGET stdg::pump)
  add_library(stdg_apr1400_m1 STATIC ${PROJECT_SOURCE_DIR}/app/apr1400/m1/m1.cpp)
  target_include_directories(stdg_apr1400_m1 PUBLIC ${PROJECT_SOURCE_DIR}/app/apr1400/m1)
  target_link_libraries(stdg_apr1400_m1 PUBLIC stdg stdg_net stdg::dg stdg::precond_kinsol stdg::steady stdg::pump)
  add_executable(apr1400_m1 ${PROJECT_SOURCE_DIR}/app/apr1400/m1/main.cpp)
  target_link_libraries(apr1400_m1 PRIVATE stdg_apr1400_m1)

  stdg_add_test(test_apr1400_m1 SOURCES test_apr1400_m1.cpp LIBS stdg_apr1400_m1 LABELS apr1400)
  target_compile_definitions(test_apr1400_m1 PRIVATE STDG_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

  # The M1 case: runs the driver and asserts the D24 certificate (WP-SS). The results file
  # goes to the build directory for the checker test below.
  set(STDG_PUMP_INAC_FILE "" CACHE FILEPATH
      "User-supplied transcription of the INAC 2015 homologous tables (data/pump/README.md)")
  set(_m1_results ${CMAKE_CURRENT_BINARY_DIR}/m1_results.json)
  stdg_add_test(test_apr1400_m1_gate SOURCES test_apr1400_m1_gate.cpp LIBS stdg_apr1400_m1 LABELS slow)
  target_compile_definitions(test_apr1400_m1_gate PRIVATE STDG_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
                             STDG_M1_RESULTS="${_m1_results}" STDG_PUMP_INAC_FILE="${STDG_PUMP_INAC_FILE}")
  set_tests_properties(test_apr1400_m1_gate PROPERTIES FIXTURES_SETUP apr1400_m1_results)
  # Strict expected failure (D40 section 2) until the model components listed by the driver
  # exist: WP-SS network residual (design brief A1 on #89), sources in network pipes (A2,
  # #119/#130), the pump node (#68), the IF97 EOS in the junctions (#125). Pending the ruling
  # on #89 (design brief B10) that D40 section 2 item 5 requires. A pass fails the run, so
  # the marker has to be removed when the components arrive.
  set_tests_properties(test_apr1400_m1_gate PROPERTIES WILL_FAIL TRUE)

  # The gate verdict is the WP-ACC checker's (PR #111, D16, D28): run it on the results file
  # once the checker is in the tree.
  set(_acc ${PROJECT_SOURCE_DIR}/app/apr1400/validation/acceptance.py)
  if(EXISTS ${_acc})
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
      add_test(NAME test_apr1400_m1_checker COMMAND ${Python3_EXECUTABLE} -I ${_acc} ${_m1_results} --gate M1)
      set_tests_properties(test_apr1400_m1_checker PROPERTIES LABELS "apr1400;slow"
                           FIXTURES_REQUIRED apr1400_m1_results WILL_FAIL TRUE)
    endif()
  endif()
endif()
