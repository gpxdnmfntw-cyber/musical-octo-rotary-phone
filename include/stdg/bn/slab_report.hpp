#pragma once
// Reported indicators of an n-phase Baer-Nunziato slab (WP-L3, issue #91). Owner: WP-L3.
//
// PLAN.md D16, D19, D27: these quantities are reported with every accepted slab; none of them
// rejects a slab, flags an element or limits dt.
//
//   kappa       = max omega dt / tau_star over the states the residual evaluates (padded
//                 volume grid of DG elements, subcell values of FV elements), omega the lock
//                 weight of T2 Def. 2.9 (0 if the lock is not active: n <= 2 or lock_off);
//   kappa_star  = u^(1/3) / (100 gamma_n), gamma_n of D17 with the slab's declared operation
//                 count: above it the D17 floor no longer resolves the non-lock terms of a lock
//                 row to u^(1/3) (D27, ADR 0027);
//   gas_slip    = max gas-gas slip / c_g,min (monitor::gas_slip; hyperbolicity with Dalton
//                 forces needs it below about 2, T2 Prop. 3.7);
//   alpha       = smallest volume fraction, number of evaluated states with some
//                 alpha_k < alpha_min (D19 indicator), the declared alpha_min;
//   extended    = number of evaluated states with status `extended` (D19 indicator).
// tau_star omega_tl(alpha_star), the third indicator of D27, is a property of the case
// (trace_liquid_frequency with the case's composition gradient) and is reported by the case.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include "stdg/bn/law.hpp"
#include "stdg/bn/monitor.hpp"
#include "stdg/bn/source.hpp"
#include "stdg/bn/state.hpp"
#include "stdg/core.hpp"

namespace stdg::bn {

struct slab_indicators {
  real kappa = 0;       ///< max omega dt / tau_star (0 without an active lock)
  real omega_max = 0;   ///< max lock weight omega
  real kappa_star = 0;  ///< u^(1/3) / (100 gamma_n) with the slab's declared operation count
  real gas_slip = 0;    ///< max gas-gas slip / c_g,min
  real alpha_smallest = std::numeric_limits<real>::infinity();
  long below_alpha_min = 0;  ///< evaluated states with some alpha_k < alpha_min
  long extended = 0;         ///< evaluated states with status extended
  long states = 0;           ///< evaluated states
  real declared_alpha_min = 0;
  bool lock_off = false;
};

/// gamma_n = n u / (1 - n u) of PLAN.md D17, u the unit round-off.
[[nodiscard]] inline real gamma_n(long n) {
  const real u = 0.5 * std::numeric_limits<real>::epsilon();
  const real nn = static_cast<real>(n);
  return nn * u / (1 - nn * u);
}

/// Indicators of the slab vector U of a SystemSlab<bn::law<...>> (for an accepted slab, call
/// before accept(), with the flags it was solved with).
template <class Slab>
[[nodiscard]] slab_indicators relaxation_indicators(const Slab& slab, std::span<const real> U) {
  const auto& L = slab.law();
  slab_indicators r;
  const real u3 = std::cbrt(std::numeric_limits<real>::epsilon());
  r.kappa_star = u3 / (100 * gamma_n(Slab::slab_operation_count));
  r.declared_alpha_min = L.relax.alpha_min;
  r.lock_off = std::remove_cvref_t<decltype(L)>::n >= 3 && L.relax.lock_off;
  const bool lock = L.relax.lock_active();
  slab.for_each_state(U, [&](const auto& q, const auto& a, index_t, bool) {
    ++r.states;
    const auto w = to_primitive(L.eos, q, a[0]);
    if (!w.valid()) return;
    if (w.status == eos_status::extended) ++r.extended;
    const monitor mo = monitors(w, L.relax);
    r.gas_slip = std::max(r.gas_slip, mo.gas_slip);
    r.alpha_smallest = std::min(r.alpha_smallest, mo.alpha_min);
    if (mo.phases_below_alpha_min > 0) ++r.below_alpha_min;
    if (lock) {
      const real om = lock_weight(w.ph[0].alpha, L.relax.alpha_star, L.relax.alpha_min);
      r.omega_max = std::max(r.omega_max, om);
    }
  });
  if (lock) r.kappa = r.omega_max * slab.dt() / L.relax.tau_star;
  return r;
}

}  // namespace stdg::bn
