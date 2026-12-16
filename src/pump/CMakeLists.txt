# Pump component (WP-PUMP, #82): homologous curves, pump model, pump volume node.
add_library(stdg_pump STATIC homologous.cpp input_report.cpp node.cpp)
add_library(stdg::pump ALIAS stdg_pump)
target_link_libraries(stdg_pump PUBLIC stdg stdg_net)
