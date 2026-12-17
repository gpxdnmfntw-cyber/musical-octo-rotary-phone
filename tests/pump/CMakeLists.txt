stdg_add_test(test_pump_curves SOURCES test_pump_curves.cpp LIBS stdg::pump LABELS pump)
stdg_add_test(test_pump_node SOURCES test_pump_node.cpp LIBS stdg::pump LABELS pump)
if(TARGET stdg::solver)
  stdg_add_test(test_pump_loop SOURCES test_pump_loop.cpp LIBS stdg::pump stdg::solver LABELS pump)
endif()

# INAC 2015 homologous set (D30, D31): not in the repository. Give the path of a user
# transcription (data/pump/README.md) to run its characterization; otherwise the test is
# reported as skipped.
set(STDG_PUMP_INAC_FILE "" CACHE FILEPATH
    "User-supplied transcription of the INAC 2015 homologous tables (data/pump/README.md)")
stdg_add_test(test_pump_inac SOURCES test_pump_inac.cpp LIBS stdg::pump LABELS pump)
target_compile_definitions(test_pump_inac PRIVATE STDG_PUMP_INAC_FILE="${STDG_PUMP_INAC_FILE}")
set_tests_properties(test_pump_inac PROPERTIES SKIP_RETURN_CODE 77)
if(STDG_PUMP_INAC_FILE)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    # The transcription must match the normalized SHA-256 recorded in data/pump/README.md.
    add_test(NAME test_pump_inac_sha256
             COMMAND ${Python3_EXECUTABLE} -I ${PROJECT_SOURCE_DIR}/tools/pump/homologous_data.py
                     sha256 ${STDG_PUMP_INAC_FILE}
                     --check 324524139a877c334d91d1135e2e1186feb22b80b64d7d5fe9f779f9db85f7c0)
    set_tests_properties(test_pump_inac_sha256 PROPERTIES LABELS pump)
  endif()
endif()

# The pump in the network (P2, #167): the homologous pump as a node model of jct::EulerNetwork.
if(TARGET stdg::sundials AND TARGET stdg::precond_kinsol)
  stdg_add_test(test_pump_network SOURCES test_pump_network.cpp
                LIBS stdg::pump stdg::dg stdg_net stdg::precond_kinsol LABELS pump jct)
  # Head against flow with the user's table (P7, ADR 0031 §1): skipped without the file.
  stdg_add_test(test_pump_network_inac SOURCES test_pump_network_inac.cpp
                LIBS stdg::pump stdg::dg stdg_net stdg::precond_kinsol LABELS pump jct)
  target_compile_definitions(test_pump_network_inac PRIVATE STDG_PUMP_INAC_FILE="${STDG_PUMP_INAC_FILE}")
  set_tests_properties(test_pump_network_inac PROPERTIES SKIP_RETURN_CODE 77)
endif()
