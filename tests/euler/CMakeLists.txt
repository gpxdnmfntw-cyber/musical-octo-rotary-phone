foreach(t IN ITEMS test_euler_eos test_euler_pointwise test_euler_fluctuation test_euler_element
                  test_euler_magnitude test_euler_friction)
  stdg_add_test(${t} SOURCES ${t}.cpp LABELS euler)
endforeach()
stdg_add_test(test_euler_friction_pipe SOURCES test_euler_friction_pipe.cpp LIBS stdg_solver_dense LABELS euler)
