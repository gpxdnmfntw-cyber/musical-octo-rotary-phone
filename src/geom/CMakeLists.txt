add_library(stdg_geom STATIC centerline.cpp mesh.cpp)
target_link_libraries(stdg_geom PUBLIC stdg)
add_library(stdg::geom ALIAS stdg_geom)
