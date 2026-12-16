# Reference IAPWS-IF97 (WP L2-R). Offline reference for the L2 Chebyshev surrogates.
add_library(stdg_if97 STATIC potential.cpp if97_basic.cpp if97_solve.cpp)
target_link_libraries(stdg_if97 PUBLIC stdg)

# Command-line evaluator on Chebyshev/uniform grids or point lists (tools/if97).
add_executable(if97_eval ${PROJECT_SOURCE_DIR}/tools/if97/if97_eval.cpp)
target_link_libraries(if97_eval PRIVATE stdg_if97)
