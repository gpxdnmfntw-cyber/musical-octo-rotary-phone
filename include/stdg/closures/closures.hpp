#pragma once
// stdg::closures: the two-phase closure set of theory chapter T9 (wall boiling, two-phase
// wall friction, interphase heat and mass transfer, interfacial drag) as pointwise kernels
// with exact derivatives. Owner: WP-CLOS (issue #92). See docs/closures.md.
// The IF97 saturation pair is in if97_pair.hpp (links stdg_if97) and is not included here.

#include "stdg/closures/interphase.hpp"
#include "stdg/closures/properties.hpp"
#include "stdg/closures/scalar.hpp"
#include "stdg/closures/sources.hpp"
#include "stdg/closures/wall.hpp"
