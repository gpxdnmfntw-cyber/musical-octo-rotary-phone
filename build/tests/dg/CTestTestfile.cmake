# CMake generated Testfile for 
# Source directory: /tmp/fix98/tests/dg
# Build directory: /tmp/fix98/build/tests/dg
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[test_dg_operators]=] "/tmp/fix98/build/tests/dg/test_dg_operators")
set_tests_properties([=[test_dg_operators]=] PROPERTIES  LABELS "dg" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/dg/CMakeLists.txt;2;stdg_add_test;/tmp/fix98/tests/dg/CMakeLists.txt;0;")
add_test([=[test_dg_jacobian]=] "/tmp/fix98/build/tests/dg/test_dg_jacobian")
set_tests_properties([=[test_dg_jacobian]=] PROPERTIES  LABELS "dg" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/dg/CMakeLists.txt;5;stdg_add_test;/tmp/fix98/tests/dg/CMakeLists.txt;0;")
add_test([=[test_dg_advection]=] "/tmp/fix98/build/tests/dg/test_dg_advection")
set_tests_properties([=[test_dg_advection]=] PROPERTIES  LABELS "dg" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/dg/CMakeLists.txt;6;stdg_add_test;/tmp/fix98/tests/dg/CMakeLists.txt;0;")
add_test([=[test_dg_burgers]=] "/tmp/fix98/build/tests/dg/test_dg_burgers")
set_tests_properties([=[test_dg_burgers]=] PROPERTIES  LABELS "dg" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/dg/CMakeLists.txt;7;stdg_add_test;/tmp/fix98/tests/dg/CMakeLists.txt;0;")
add_test([=[test_dg_solver]=] "/tmp/fix98/build/tests/dg/test_dg_solver")
set_tests_properties([=[test_dg_solver]=] PROPERTIES  LABELS "dg" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/dg/CMakeLists.txt;8;stdg_add_test;/tmp/fix98/tests/dg/CMakeLists.txt;0;")
add_test([=[test_dg_theory]=] "/tmp/fix98/build/tests/dg/test_dg_theory")
set_tests_properties([=[test_dg_theory]=] PROPERTIES  LABELS "dg" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/dg/CMakeLists.txt;9;stdg_add_test;/tmp/fix98/tests/dg/CMakeLists.txt;0;")
