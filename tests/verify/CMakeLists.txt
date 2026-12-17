# Verification references (WP L1-V): exact/manufactured solutions and their self-tests.
stdg_add_test(test_verify_riemann SOURCES test_verify_riemann.cpp LABELS verify)
stdg_add_test(test_verify_nozzle SOURCES test_verify_nozzle.cpp LABELS verify)
stdg_add_test(test_verify_mms SOURCES test_verify_mms.cpp LABELS verify)
stdg_add_test(test_verify_misc SOURCES test_verify_misc.cpp LABELS verify)
stdg_add_test(test_verify_gates SOURCES test_verify_gates.cpp LABELS verify)
target_compile_definitions(test_verify_gates PRIVATE STDG_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# Independent symbolic check of the generated MMS sources (needs python3 + sympy + mpmath,
# see tools/verification/requirements.txt); skipped if unavailable.
add_executable(mms_dump mms_dump.cpp)
target_link_libraries(mms_dump PRIVATE stdg)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import sympy, mpmath"
                  RESULT_VARIABLE _py_ok OUTPUT_QUIET ERROR_QUIET)
  if(_py_ok EQUAL 0)
    add_test(NAME verify_mms_symbolic
             COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/verification/mms_gen.py
                     check --dump $<TARGET_FILE:mms_dump>)
    set_tests_properties(verify_mms_symbolic PROPERTIES LABELS verify TIMEOUT 600)
  else()
    message(STATUS "sympy/mpmath not found: symbolic MMS check (verify_mms_symbolic) disabled")
  endif()
endif()

# D17 low-Mach gates LM-1 (N = 0 member) and LM-3 with real KINSOL (PLAN.md D17, ADR 0017).
if(TARGET stdg::precond_kinsol AND TARGET stdg::dg)
  stdg_add_test(test_verify_lowmach SOURCES test_verify_lowmach.cpp
                LIBS stdg::precond_kinsol stdg::dg LABELS verify)
endif()
