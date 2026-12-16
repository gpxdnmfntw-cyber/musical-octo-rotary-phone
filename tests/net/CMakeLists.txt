stdg_add_test(test_net SOURCES test_net.cpp LIBS stdg_net LABELS net)
target_compile_definitions(test_net PRIVATE
  STDG_NET_EXAMPLES="${PROJECT_SOURCE_DIR}/docs/examples/net")
