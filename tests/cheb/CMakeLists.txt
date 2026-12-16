# Test sources looping over the polynomial degree N <= 16 are compiled twice, for
# N = 1..8 and N = 9..16 (see cheb_test_util.hpp), to bound per-TU compile time.
function(stdg_cheb_split_test name)
  foreach(range IN ITEMS "1;8" "9;16")
    list(GET range 0 lo)
    list(GET range 1 hi)
    stdg_add_test(${name}_n${lo}_${hi} SOURCES ${name}.cpp LABELS cheb)
    target_compile_definitions(${name}_n${lo}_${hi} PRIVATE STDG_CHEB_TEST_NMIN=${lo}
                                                            STDG_CHEB_TEST_NMAX=${hi})
  endforeach()
endfunction()

stdg_cheb_split_test(test_cheb_basis)
stdg_add_test(test_cheb_calculus SOURCES test_cheb_calculus.cpp LABELS cheb)
stdg_cheb_split_test(test_cheb_product)
stdg_cheb_split_test(test_cheb_legendre)
stdg_cheb_split_test(test_cheb_time_dg)
stdg_add_test(test_cheb_spectral SOURCES test_cheb_spectral.cpp LABELS cheb)
stdg_add_test(test_cheb_tensor SOURCES test_cheb_tensor.cpp LABELS cheb)
stdg_add_test(test_cheb_noalloc SOURCES test_cheb_noalloc.cpp LABELS cheb)
stdg_add_test(test_cheb_runtime SOURCES test_cheb_runtime.cpp LABELS cheb)
stdg_cheb_split_test(test_cheb_typed)
stdg_cheb_split_test(test_cheb_projection)
stdg_add_test(test_cheb_bernstein SOURCES test_cheb_bernstein.cpp LABELS cheb)
