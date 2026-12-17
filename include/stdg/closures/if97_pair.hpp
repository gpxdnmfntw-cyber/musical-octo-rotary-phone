#pragma once
// IAPWS-IF97 saturation pair for the closures: liquid = region 1, vapour = region 2 (both
// also used for metastable states near saturation, as in the T9 checks, t9_common.py).
// Owner: WP-CLOS (issue #92). Link with stdg_if97.
//
// With p_1 = p_2 the root of g_1 = g_2 is the saturation temperature of the (region 1,
// region 2) pair; it differs from the region-4 equation by the IF97 inconsistency (a few mK).
// T9 §9 item 2 asks for the pair of the runtime EOS so that Prop. 2.4 holds exactly; this
// pair is the reference one (docs/closures.md).

#include "stdg/closures/properties.hpp"
#include "stdg/eos/if97/if97.hpp"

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

}  // namespace stdg::closures
