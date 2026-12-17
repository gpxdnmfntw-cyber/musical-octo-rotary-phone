#pragma once
// Umbrella header for the quasi-1D Euler kernels (WP L1-A, issue #38; wall friction and form
// losses WP-FRIC, issue #85). See docs/euler.md and docs/friction.md.

#include "stdg/euler/dual.hpp"           // IWYU pragma: export
#include "stdg/euler/element.hpp"        // IWYU pragma: export
#include "stdg/euler/eos.hpp"            // IWYU pragma: export
#include "stdg/euler/fluctuation.hpp"    // IWYU pragma: export
#include "stdg/euler/friction.hpp"       // IWYU pragma: export
#include "stdg/euler/source_kernel.hpp"  // IWYU pragma: export
#include "stdg/euler/state.hpp"          // IWYU pragma: export
