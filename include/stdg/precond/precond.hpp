#pragma once
// Umbrella header for stdg::precond (WP L1-E, #44). The KINSOL glue
// (stdg/precond/network_preconditioner.hpp) needs SUNDIALS and is not included here.

#include "stdg/precond/block_line.hpp"  // IWYU pragma: export
#include "stdg/precond/low_rank.hpp"    // IWYU pragma: export
#include "stdg/precond/network.hpp"     // IWYU pragma: export
#include "stdg/precond/reuse.hpp"       // IWYU pragma: export
#include "stdg/precond/slab_scaling.hpp"  // IWYU pragma: export
