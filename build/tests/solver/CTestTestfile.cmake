# CMake generated Testfile for 
# Source directory: /tmp/fix98/tests/solver
# Build directory: /tmp/fix98/build/tests/solver
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[test_dense_lu]=] "/tmp/fix98/build/tests/solver/test_dense_lu")
set_tests_properties([=[test_dense_lu]=] PROPERTIES  LABELS "solver" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/solver/CMakeLists.txt;1;stdg_add_test;/tmp/fix98/tests/solver/CMakeLists.txt;0;")
add_test([=[test_kinsol_basic]=] "/tmp/fix98/build/tests/solver/test_kinsol_basic")
set_tests_properties([=[test_kinsol_basic]=] PROPERTIES  LABELS "solver" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/solver/CMakeLists.txt;4;stdg_add_test;/tmp/fix98/tests/solver/CMakeLists.txt;0;")
add_test([=[test_kinsol_bratu]=] "/tmp/fix98/build/tests/solver/test_kinsol_bratu")
set_tests_properties([=[test_kinsol_bratu]=] PROPERTIES  LABELS "solver" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/solver/CMakeLists.txt;5;stdg_add_test;/tmp/fix98/tests/solver/CMakeLists.txt;0;")
add_test([=[test_kinsol_constraints]=] "/tmp/fix98/build/tests/solver/test_kinsol_constraints")
set_tests_properties([=[test_kinsol_constraints]=] PROPERTIES  LABELS "solver" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/solver/CMakeLists.txt;6;stdg_add_test;/tmp/fix98/tests/solver/CMakeLists.txt;0;")
add_test([=[test_kinsol_anderson]=] "/tmp/fix98/build/tests/solver/test_kinsol_anderson")
set_tests_properties([=[test_kinsol_anderson]=] PROPERTIES  LABELS "solver" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/solver/CMakeLists.txt;8;stdg_add_test;/tmp/fix98/tests/solver/CMakeLists.txt;0;")
add_test([=[test_kinsol_robustness]=] "/tmp/fix98/build/tests/solver/test_kinsol_robustness")
set_tests_properties([=[test_kinsol_robustness]=] PROPERTIES  LABELS "solver" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/solver/CMakeLists.txt;10;stdg_add_test;/tmp/fix98/tests/solver/CMakeLists.txt;0;")
add_test([=[test_kinsol_globalization]=] "/tmp/fix98/build/tests/solver/test_kinsol_globalization")
set_tests_properties([=[test_kinsol_globalization]=] PROPERTIES  LABELS "solver" _BACKTRACE_TRIPLES "/tmp/fix98/CMakeLists.txt;55;add_test;/tmp/fix98/tests/solver/CMakeLists.txt;12;stdg_add_test;/tmp/fix98/tests/solver/CMakeLists.txt;0;")
