foreach(t IN ITEMS test_euler_eos test_euler_pointwise test_euler_fluctuation test_euler_element)
  stdg_add_test(${t} SOURCES ${t}.cpp LABELS euler)
endforeach()
