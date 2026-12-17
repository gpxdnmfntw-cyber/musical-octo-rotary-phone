#pragma once
// Slab-by-slab march for the systems tests that also counts the slabs KINSOL accepted at the
// initial guess (zero Newton iterations), reported per D17 (ADR 0017, gate LM-3).
#include <functional>
#include <span>

#include "stdg/dg/march.hpp"

namespace stdg::test_march {

struct Counted {
  dg::MarchStats st;
  long zero_iteration_slabs = 0;
};

template <class Slab>
Counted march_counted(solver::Context& ctx, Slab& slab, index_t nsteps, real dt, const dg::MarchOptions& mo = {},
                      const std::function<void(std::span<const real>)>& on_slab = {}) {
  Counted c;
  for (index_t k = 0; k < nsteps; ++k) {
    const dg::MarchStats s = dg::march(ctx, slab, 1, dt, mo, on_slab);
    c.st.slabs += s.slabs;
    c.st.newton += s.newton;
    c.st.krylov += s.krylov;
    c.st.residuals += s.residuals;
    c.st.prec_setups += s.prec_setups;
    c.st.max_newton = std::max(c.st.max_newton, s.max_newton);
    c.st.max_krylov = std::max(c.st.max_krylov, s.max_krylov);
    c.st.max_mass_defect = std::max(c.st.max_mass_defect, s.max_mass_defect);
    c.st.max_mass_change = std::max(c.st.max_mass_change, s.max_mass_change);
    c.st.final_fnorm = std::max(c.st.final_fnorm, s.final_fnorm);
    if (s.newton == 0) ++c.zero_iteration_slabs;
    if (!s.converged) {
      c.st.converged = false;
      c.st.first_failure = s.first_failure;
      break;
    }
  }
  return c;
}

}  // namespace stdg::test_march
