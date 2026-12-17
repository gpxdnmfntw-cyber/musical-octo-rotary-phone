# Runtime EOS candidate (B), f(rho, T) (WP L2-C, issue #54). Test tables are fitted to the
# IF97 reference at start-up (surrogate_b_test_tables.hpp).
stdg_add_test(test_surrogate_b_if97 SOURCES test_surrogate_b_if97.cpp LIBS stdg_if97 LABELS eos)
# Includes the L1-A concept checks where include/stdg/euler/eos.hpp is present.
stdg_add_test(test_surrogate_b_derivatives SOURCES test_surrogate_b_derivatives.cpp LIBS stdg_if97 LABELS eos)
stdg_add_test(test_surrogate_b_inversion SOURCES test_surrogate_b_inversion.cpp LIBS stdg_if97 LABELS eos)
# Measurements (prints); asserts only that the two formulations agree.
stdg_add_test(bench_surrogate_b SOURCES bench_surrogate_b.cpp LIBS stdg_if97 LABELS "eos;bench")
# On the table file of the fitting pipeline (L2-A, format v1): only where the reader and
# the candidate (B) data file are present.
if(EXISTS ${PROJECT_SOURCE_DIR}/include/stdg/eos/table/table.hpp AND
   EXISTS ${PROJECT_SOURCE_DIR}/data/eos/if97_surrogate_B.txt)
  stdg_add_test(test_surrogate_b_table_file SOURCES test_surrogate_b_table_file.cpp LIBS stdg_if97 LABELS eos)
  target_compile_definitions(test_surrogate_b_table_file PRIVATE STDG_EOS_TABLE_DIR="${PROJECT_SOURCE_DIR}/data/eos")
endif()
