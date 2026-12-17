#pragma once
// Point kinetics, decay heat and Xe/Sm poisoning in space-time Chebyshev DG (WP L2b-PK, #57;
// spec docs/theory/T4-point-kinetics.md; guide docs/kinetics.md).
#include "stdg/kinetics/decay_heat_data.hpp"
#include "stdg/kinetics/galerkin.hpp"
#include "stdg/kinetics/model.hpp"
#include "stdg/kinetics/poison_data.hpp"
#include "stdg/kinetics/slab.hpp"
#include "stdg/kinetics/step_guard.hpp"
