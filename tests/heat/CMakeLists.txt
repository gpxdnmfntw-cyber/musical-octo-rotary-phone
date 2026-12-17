# Tests of the heat-structure module (WP-HS, issue #96). The slab component needs the
# KINSOL slab system (stdg::dg); the axial mesh of a structure is a geom::Centerline
# (stdg::geom, D51).
stdg_add_test(test_heat_materials SOURCES test_heat_materials.cpp LIBS stdg::geom LABELS heat)
stdg_add_test(test_heat_closures SOURCES test_heat_closures.cpp LIBS stdg_if97 stdg::geom LABELS heat)
if(TARGET stdg::sundials)
  stdg_add_test(test_heat_steady SOURCES test_heat_steady.cpp LIBS stdg::dg stdg::geom LABELS heat)
  # `slow` (ADR 0042 section 3): 218 s with g++, 1705 s under ASan.
  stdg_add_test(test_heat_transient SOURCES test_heat_transient.cpp LIBS stdg::dg stdg::geom LABELS heat slow)
  stdg_add_test(test_heat_jacobian SOURCES test_heat_jacobian.cpp LIBS stdg::dg stdg_if97 stdg::geom LABELS heat)
  stdg_add_test(test_heat_coupled SOURCES test_heat_coupled.cpp LIBS stdg::dg stdg_if97 stdg::geom LABELS heat)
endif()
