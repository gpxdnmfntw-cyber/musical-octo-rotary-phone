# CMake generated Testfile for 
# Source directory: /tmp/fix98/tests/verify
# Build directory: /tmp/fix98/build/tests/verify
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[test_verify_riemann]=] "/tmp/fix98/build/tests/verify/test_verify_riemann")
set_tests_properties([=[test_verify_riemann]=] PROPERTIES  LABELS "verify" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/verify/CMakeLists.txt;2;stdg_add_test;/tmp/fix98/tests/verify/CMakeLists.txt;0;")
add_test([=[test_verify_nozzle]=] "/tmp/fix98/build/tests/verify/test_verify_nozzle")
set_tests_properties([=[test_verify_nozzle]=] PROPERTIES  LABELS "verify" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/verify/CMakeLists.txt;3;stdg_add_test;/tmp/fix98/tests/verify/CMakeLists.txt;0;")
add_test([=[test_verify_mms]=] "/tmp/fix98/build/tests/verify/test_verify_mms")
set_tests_properties([=[test_verify_mms]=] PROPERTIES  LABELS "verify" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/verify/CMakeLists.txt;4;stdg_add_test;/tmp/fix98/tests/verify/CMakeLists.txt;0;")
add_test([=[test_verify_misc]=] "/tmp/fix98/build/tests/verify/test_verify_misc")
set_tests_properties([=[test_verify_misc]=] PROPERTIES  LABELS "verify" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/verify/CMakeLists.txt;5;stdg_add_test;/tmp/fix98/tests/verify/CMakeLists.txt;0;")
add_test([=[test_verify_gates]=] "/tmp/fix98/build/tests/verify/test_verify_gates")
set_tests_properties([=[test_verify_gates]=] PROPERTIES  LABELS "verify" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/verify/CMakeLists.txt;6;stdg_add_test;/tmp/fix98/tests/verify/CMakeLists.txt;0;")
add_test([=[verify_mms_symbolic]=] "/usr/local/bin/python3" "/tmp/fix98/tools/verification/mms_gen.py" "check" "--dump" "/tmp/fix98/build/tests/verify/mms_dump")
set_tests_properties([=[verify_mms_symbolic]=] PROPERTIES  LABELS "verify" TIMEOUT "600" _BACKTRACE_TRIPLES "/tmp/fix98/tests/verify/CMakeLists.txt;18;add_test;/tmp/fix98/tests/verify/CMakeLists.txt;0;")
