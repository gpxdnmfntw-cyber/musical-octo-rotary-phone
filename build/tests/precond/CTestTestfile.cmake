# CMake generated Testfile for 
# Source directory: /tmp/fix98/tests/precond
# Build directory: /tmp/fix98/build/tests/precond
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[test_precond_line]=] "/tmp/fix98/build/tests/precond/test_precond_line")
set_tests_properties([=[test_precond_line]=] PROPERTIES  LABELS "precond" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/precond/CMakeLists.txt;1;stdg_add_test;/tmp/fix98/tests/precond/CMakeLists.txt;0;")
add_test([=[test_precond_network]=] "/tmp/fix98/build/tests/precond/test_precond_network")
set_tests_properties([=[test_precond_network]=] PROPERTIES  LABELS "precond" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/precond/CMakeLists.txt;2;stdg_add_test;/tmp/fix98/tests/precond/CMakeLists.txt;0;")
add_test([=[test_precond_lowmach]=] "/tmp/fix98/build/tests/precond/test_precond_lowmach")
set_tests_properties([=[test_precond_lowmach]=] PROPERTIES  LABELS "precond" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/precond/CMakeLists.txt;4;stdg_add_test;/tmp/fix98/tests/precond/CMakeLists.txt;0;")
add_test([=[test_precond_kinsol]=] "/tmp/fix98/build/tests/precond/test_precond_kinsol")
set_tests_properties([=[test_precond_kinsol]=] PROPERTIES  LABELS "precond" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/precond/CMakeLists.txt;7;stdg_add_test;/tmp/fix98/tests/precond/CMakeLists.txt;0;")
