add_library(stdg_net STATIC timeseries.cpp parse.cpp build.cpp layout.cpp)
target_link_libraries(stdg_net PUBLIC stdg stdg_geom)
add_library(stdg::net ALIAS stdg_net)
