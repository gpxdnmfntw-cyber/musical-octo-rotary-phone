#pragma once
// Slab-by-slab time marching of a single DG component with KINSOL. Owner: WP L0-D.

#include <algorithm>
#include <cmath>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/solver/kinsol_solver.hpp"

namespace stdg::dg {

struct MarchOptions {
  SlabSystem::Preconditioner preconditioner = SlabSystem::Preconditioner::block_jacobi;
  /// Exact J v (tangent kernel; default) or KINSOL's difference quotient. The exact tangent
  /// is linearized at the current iterate with its branches fixed (T1 C10, Rem. 5.6(i)). The
  /// difference quotient differentiates across kinks: the default initial guess is
  /// constant in tau, so the slab-max speed is an exact tie over the tau-nodes at every
  /// face and F is not differentiable there; v -> F'(u; v) is then not linear (see docs/dg.md).
  bool exact_jv = true;
  /// Source of T in the D17 scaling (SlabSystem::ScalingSource; default: recompute at u0).
  SlabSystem::ScalingSource scaling_source = SlabSystem::ScalingSource::recompute;
  /// KINSOL settings. Library defaults only (PLAN.md D16): fnormtol = uround^(1/3),
  /// scsteptol = uround^(2/3), Eisenstat-Walker forcing, KINSOL iteration limits; the
  /// slab's scaling hook (ScalarSlab::scaling) makes these defaults mean "solved to the
  /// rounding level of the residual". Studies may change Krylov sizes explicitly.
  solver::KinsolOptions kinsol{};
};

struct MarchStats {
  index_t slabs = 0;
  long newton = 0;           ///< total nonlinear iterations
  long krylov = 0;           ///< total Krylov iterations
  long residuals = 0;        ///< residual evaluations (incl. difference-quotient J v)
  long prec_setups = 0;
  long held_starts = 0;        ///< slabs that started on a held preconditioner (KinsolOptions::reuse)
  long budget_refreshes = 0;   ///< linear solves stopped by the Krylov budget, each with a refresh
  long failure_refreshes = 0;  ///< slabs repeated with a fresh preconditioner after a failure
  long max_newton = 0;       ///< max nonlinear iterations in one slab
  long max_krylov = 0;       ///< max Krylov iterations in one slab
  bool converged = true;     ///< every slab converged
  std::string first_failure; ///< KINSOL message of the first failed slab
  real max_mass_defect = 0;  ///< max |Delta mass - (dx/2) sum int R| over slabs (round-off)
  real max_mass_change = 0;  ///< max |Delta mass| over slabs
  real final_fnorm = 0;      ///< max ||F||_inf after the solve over slabs

  [[nodiscard]] real newton_per_slab() const {
    return slabs > 0 ? static_cast<real>(newton) / static_cast<real>(slabs) : 0;
  }
  [[nodiscard]] real krylov_per_newton() const {
    return newton > 0 ? static_cast<real>(krylov) / static_cast<real>(newton) : 0;
  }
};

/// Advance `slab` (a ScalarSlab-like component with set_dt/initial_guess/accept/mass/
/// residual_mass) by `nsteps` slabs of size dt. `on_slab(U)` is called with each converged
/// slab solution before it is accepted (diagnostics). Stops at the first failed slab.
template <class Slab>
MarchStats march(solver::Context& ctx, Slab& slab, index_t nsteps, real dt,
                 const MarchOptions& mo = {},
                 const std::function<void(std::span<const real>)>& on_slab = {}) {
  slab.set_dt(dt);
  SlabSystem sys;
  sys.add(slab);
  solver::KinsolOptions ko = mo.kinsol;
  solver::KinsolSolver kin(ctx, sys.problem({mo.preconditioner, mo.exact_jv, mo.scaling_source}), ko);

  const auto n = static_cast<std::size_t>(sys.size());
  std::vector<real> U(n), R(n);
  MarchStats st;
  for (index_t s = 0; s < nsteps; ++s) {
    slab.initial_guess(U);
    const solver::SolveResult r = kin.solve(U);
    ++st.slabs;
    st.newton += r.stats.nonlinear_iterations;
    st.krylov += r.stats.linear_iterations;
    st.residuals += r.stats.residual_evaluations + r.stats.linear_residual_evaluations;
    st.prec_setups += r.stats.preconditioner_setups;
    st.held_starts += r.stats.held_starts;
    st.budget_refreshes += r.stats.budget_refreshes;
    st.failure_refreshes += r.stats.failure_refreshes;
    st.max_newton = std::max(st.max_newton, r.stats.nonlinear_iterations);
    st.max_krylov = std::max(st.max_krylov, r.stats.linear_iterations);
    if (!r.converged()) {
      st.converged = false;
      st.first_failure = r.message;
      break;
    }
    sys.residual(U, R);
    real fn = 0;
    for (const real v : R) fn = std::max(fn, std::abs(v));
    st.final_fnorm = std::max(st.final_fnorm, fn);
    if (on_slab) on_slab(U);
    const real m0 = slab.mass();
    const real dm_res = slab.residual_mass(R);
    slab.accept(U);
    const real dm = slab.mass() - m0;
    st.max_mass_change = std::max(st.max_mass_change, std::abs(dm));
    st.max_mass_defect = std::max(st.max_mass_defect, std::abs(dm - dm_res));
  }
  return st;
}

}  // namespace stdg::dg
