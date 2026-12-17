stdg_add_test(test_net SOURCES test_net.cpp LIBS stdg_net LABELS net)
target_compile_definitions(test_net PRIVATE
  STDG_NET_EXAMPLES="${PROJECT_SOURCE_DIR}/docs/examples/net"
  STDG_APR1400_NET="${PROJECT_SOURCE_DIR}/app/apr1400/primary.net")
