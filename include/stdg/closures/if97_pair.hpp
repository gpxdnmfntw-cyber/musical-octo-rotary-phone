#pragma once
// IAPWS-IF97 saturation pair for the closures: liquid = region 1, vapour = region 2 (both
// also used for metastable states near saturation, as in the T9 checks, t9_common.py).
// Owner: WP-CLOS (issue #92). Link with stdg_if97.
//
// With p_1 = p_2 the root of g_1 = g_2 is the saturation temperature of the (region 1,
// region 2) pair; it differs from the region-4 equation by the IF97 inconsistency (a few mK).
// T9 §9 item 2 asks for the pair of the runtime EOS so that Prop. 2.4 holds exactly; this
// pair is the reference one (docs/closures.md).

#include <algorithm>
#include <limits>

#include "stdg/closures/properties.hpp"
#include "stdg/closures/sources.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/heat/closure.hpp"

namespace stdg::closures {

namespace detail {
[[nodiscard]] inline gibbs_point from_if97(const eos::GibbsState& s) {
  gibbs_point r;
  r.g = s.g(0, 0);
  r.g_p = s.g(1, 0);
  r.g_T = s.g(0, 1);
  r.g_pp = s.g(2, 0);
  r.g_pT = s.g(1, 1);
  r.g_TT = s.g(0, 2);
  return r;
}
}  // namespace detail

/// Liquid water, IF97 region 1 basic equation.
struct if97_liquid {
  [[nodiscard]] gibbs_point gibbs(real p, real T) const { return detail::from_if97(eos::if97::region1_gibbs(p, T)); }
};
/// Steam, IF97 region 2 basic equation.
struct if97_vapour {
  [[nodiscard]] gibbs_point gibbs(real p, real T) const { return detail::from_if97(eos::if97::region2_gibbs(p, T)); }
};
static_assert(GibbsPhase<if97_liquid> && GibbsPhase<if97_vapour>);

/// Saturation point of the IF97 pair, Newton started at the region-4 T_s of the mean pressure.
template <class S>
[[nodiscard]] saturation_point<S> if97_saturation(const S& p1, const S& p2, saturation_solution* out = nullptr) {
  const real T0 = eos::if97::Tsat(0.5 * (value(p1) + value(p2)));
  return saturation(if97_liquid{}, if97_vapour{}, p1, p2, T0, out);
}

/// Phase point of an IF97 basic equation (region 1 for the liquid, region 2 for the vapour)
/// at (p, T), with velocity u and volume fraction alpha; mu and lambda from
/// stdg::eos::transport (heat::water_transport), lambda the full IAPWS R15-11 value including
/// the critical enhancement lambda_2 (ADR 0032 §7, ADR 0075).
[[nodiscard]] inline phase_point<real> if97_phase_point(bool liquid, real alpha, real p, real T, real u) {
  const eos::GibbsState gs = liquid ? eos::if97::region1_gibbs(p, T) : eos::if97::region2_gibbs(p, T);
  const eos::Properties P = eos::properties(gs);
  const heat::WaterTransport& w = heat::water_transport();
  phase_point<real> ph;
  ph.alpha = alpha;
  ph.rho = P.rho;
  ph.u = u;
  ph.p = p;
  ph.T = T;
  ph.h = P.h;
  ph.s = P.s;
  ph.cp = P.cp;
  ph.mu = w.viscosity(P.rho, T);
  ph.lambda = w.conductivity(eos::transport::iapws::basic_thermo_inputs<real>{P.rho, T, P.cp, P.cv, 1.0 / P.dpdrho_T, ph.mu});
  return ph;
}

/// Prandtl range of steam from IF97 region 2 and stdg::eos::transport (ADR 0073 §5: the
/// monotonicity check of the vapour channel runs over the vapour range, not over the liquid
/// default of PR #118): min and max of mu c_p / lambda over p in [p_lo, p_hi] (np + 1 points)
/// and T from the region-4 saturation temperature to superheat_max above it (nt + 1 points).
/// T9 §9: 1 to 15 MPa, saturation to 30 K superheat.
[[nodiscard]] inline prandtl_range if97_vapour_prandtl_range(real p_lo, real p_hi, real superheat_max, int np = 56,
                                                            int nt = 30) {
  expects(p_lo > 0 && p_hi >= p_lo && superheat_max >= 0 && np > 0 && nt > 0,
          "closures::if97_vapour_prandtl_range: 0 < p_lo <= p_hi, superheat >= 0");
  prandtl_range r{std::numeric_limits<real>::infinity(), 0.0};
  for (int i = 0; i <= np; ++i) {
    const real p = p_lo + (p_hi - p_lo) * i / np;
    const real Ts = eos::if97::Tsat(p);
    for (int j = 0; j <= nt; ++j) {
      const auto v = if97_phase_point(false, 1.0, p, Ts + superheat_max * j / nt, 0.0);
      const real Pr = v.mu * v.cp / v.lambda;
      r.lo = std::min(r.lo, Pr);
      r.hi = std::max(r.hi, Pr);
    }
  }
  return r;
}

/// The vapour Prandtl range of T9 §9 for the M2 configuration: 1 to 15 MPa, saturation to
/// 30 K superheat.
[[nodiscard]] inline prandtl_range m2_vapour_prandtl_range() { return if97_vapour_prandtl_range(1.0e6, 15.0e6, 30.0); }

}  // namespace stdg::closures
