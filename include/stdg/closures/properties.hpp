#pragma once
// Inputs of the two-phase closures: phase properties, the saturation point of the pair with
// the two-pressure saturation temperature (T9 Def. 2.2), and the surface tension of water.
// Owner: WP-CLOS (issue #92). Theory: T9 §1, §2 (PR #120); docs/closures.md.
//
// The closures are pointwise kernels in the PROPERTIES of the two phases (phase_point) and
// of the pair (saturation_point), and in the wall surface temperature T_w. The derivatives
// with respect to the BN state follow by the chain rule from the EOS that produced the
// properties (the dual numbers carry it); the closures themselves add no EOS call. The
// saturation point is computed by saturation() from two phase Gibbs functions g_k(p, T)
// (concept GibbsPhase): IF97 regions 1/2 (if97_pair.hpp) or an analytic pair (stiffened
// gas, below). T9 §9 item 2 asks for the saturation pair of the runtime surrogate; that pair
// needs g(p, T) of the surrogate and is part of the slab hookup (docs/closures.md, follow-ups).

#include <cmath>
#include <concepts>
#include <limits>

#include "stdg/closures/scalar.hpp"
#include "stdg/core.hpp"

namespace stdg::closures {

/// Phase k (0 = liquid, 1 = vapour) at a collocation node. Units SI: alpha [-], rho [kg/m^3],
/// u [m/s], p [Pa], T [K], h [J/kg], s [J/(kg K)], mu [Pa s], lambda [W/(m K)], cp [J/(kg K)].
template <class S>
struct phase_point {
  S alpha{0.0}, rho{0.0}, u{0.0}, p{0.0}, T{0.0}, h{0.0}, s{0.0}, mu{0.0}, lambda{0.0}, cp{0.0};
  /// Specific Gibbs energy g = h - T s.
  [[nodiscard]] S g() const { return h - T * s; }
};

/// Saturation point of the pair (T9 Def. 2.2): T = T_s(p_1, p_2), h1 = h_1(p_1, T_s),
/// h2 = h_2(p_2, T_s) (the saturation enthalpies of each phase at its own pressure),
/// sigma = surface tension at T_s.
template <class S>
struct saturation_point {
  S T{0.0}, h1{0.0}, h2{0.0}, sigma{0.0};
  /// h_fg = h_2s - h_1s.
  [[nodiscard]] S hfg() const { return h2 - h1; }
};

// ---------------------------------------------------------------------------------------
// Surface tension of water, IAPWS R1-76(2014).

/// Constants of IAPWS R1-76(2014), "Revised Release on Surface Tension of Ordinary Water
/// Substance", Moscow 2014 (read: iapws.org, PDF SHA-256 77d07ae4...587d, docs/closures.md):
/// sigma = B tau^mu (1 + b tau), tau = 1 - T/T_c, T_c = 647.096 K, B = 235.8 mN/m,
/// b = -0.625, mu = 1.256; valid from the triple point to T_c.
struct iapws_r1_76 {
  static constexpr real Tc = 647.096;
  static constexpr real B = 235.8e-3;
  static constexpr real b = -0.625;
  static constexpr real mu = 1.256;
};

/// Surface tension of water [N/m] at T [K], IAPWS R1-76(2014). T < T_c.
template <class S>
[[nodiscard]] S surface_tension(const S& T) {
  const S tau = S(1.0) - T / iapws_r1_76::Tc;
  return s_pow(tau, iapws_r1_76::mu) * (S(1.0) + tau * iapws_r1_76::b) * iapws_r1_76::B;
}

// ---------------------------------------------------------------------------------------
// Phase Gibbs functions and the two-pressure saturation temperature.

/// g(p, T) [J/kg] and its partials to second order, (p [Pa], T [K]).
struct gibbs_point {
  real g = 0, g_p = 0, g_T = 0, g_pp = 0, g_pT = 0, g_TT = 0;
  [[nodiscard]] real v() const noexcept { return g_p; }
  [[nodiscard]] real s() const noexcept { return -g_T; }
  [[nodiscard]] real h(real T) const noexcept { return g - T * g_T; }
  [[nodiscard]] real cp(real T) const noexcept { return -T * g_TT; }
  /// (dh/dp)_T = v - T (dv/dT)_p.
  [[nodiscard]] real h_p(real T) const noexcept { return g_p - T * g_pT; }
};

/// A phase whose Gibbs function g(p, T) can be evaluated (real arguments).
template <class G>
concept GibbsPhase = requires(const G& ph, real p, real T) {
  { ph.gibbs(p, T) } -> std::same_as<gibbs_point>;
};

/// Stiffened gas in (p, T): v = (gamma - 1) c_v T / (p + p_inf), h = gamma c_v T + q,
/// s = c_v [gamma ln T + (1 - gamma) ln(p + p_inf)] + s0. With
/// s0 = s_ref + gamma c_v ln((gamma - 1) c_v) it is the same material as bn::stiffened_gas
/// (the (rho, e) form of O. Le Metayer, J. Massoni, R. Saurel, Int. J. Therm. Sci. 43 (2004)
/// 265-276). Used as an analytic saturation pair in the tests.
struct stiffened_gibbs {
  real gamma = 1.4, p_inf = 0, cv = 1, q = 0, s0 = 0;
  [[nodiscard]] gibbs_point gibbs(real p, real T) const noexcept {
    const real P = p + p_inf;
    const real s = cv * (gamma * std::log(T) + (1 - gamma) * std::log(P)) + s0;
    const real h = gamma * cv * T + q;
    gibbs_point r;
    r.g = h - T * s;
    r.g_p = (gamma - 1) * cv * T / P;
    r.g_T = -s;
    r.g_pp = -(gamma - 1) * cv * T / (P * P);
    r.g_pT = (gamma - 1) * cv / P;
    r.g_TT = -gamma * cv / T;
    return r;
  }
};
static_assert(GibbsPhase<stiffened_gibbs>);

/// Real saturation solution: T_s, both Gibbs points at T_s, and dT_s/dp_1, dT_s/dp_2 of
/// T9 Def. 2.2 (implicit function theorem on g_1(p_1, T) = g_2(p_2, T)).
struct saturation_solution {
  real T = 0;
  gibbs_point liquid, vapour;
  real dT_dp1 = 0, dT_dp2 = 0;
  int iterations = 0;
};

/// Newton on f(T) = g_1(p_1, T) - g_2(p_2, T), f'(T) = s_2 - s_1, from T0. Stops when a step
/// no longer decreases in magnitude (round-off reached; no tolerance, D16) or is zero.
/// Throws contract_violation if s_2 <= s_1 is met or no root is reached in 100 steps.
template <GibbsPhase L, GibbsPhase V>
[[nodiscard]] saturation_solution solve_saturation(const L& liquid, const V& vapour, real p1, real p2, real T0) {
  expects(std::isfinite(p1) && std::isfinite(p2) && std::isfinite(T0) && T0 > 0,
          "closures::solve_saturation: finite pressures and T0 > 0");
  saturation_solution r;
  real T = T0, last = std::numeric_limits<real>::infinity();
  for (int it = 1; it <= 100; ++it) {
    const gibbs_point a = liquid.gibbs(p1, T), b = vapour.gibbs(p2, T);
    const real ds = b.s() - a.s();
    expects(ds > 0 && std::isfinite(ds), "closures::solve_saturation: s_2 > s_1 required (T9 Def. 2.2)");
    const real dT = -(a.g - b.g) / ds;
    r.iterations = it;
    if (!(std::abs(dT) < last)) break;  // round-off reached: keep T (the previous iterate)
    T += dT;
    last = std::abs(dT);
    if (dT == 0) break;
  }
  expects(std::isfinite(T) && T > 0 && r.iterations < 100, "closures::solve_saturation: no root");
  r.T = T;
  r.liquid = liquid.gibbs(p1, T);
  r.vapour = vapour.gibbs(p2, T);
  const real ds = r.vapour.s() - r.liquid.s();
  r.dT_dp1 = -r.liquid.v() / ds;
  r.dT_dp2 = r.vapour.v() / ds;
  return r;
}

/// The saturation point with exact first derivatives in (p_1, p_2): T_s by Def. 2.2,
/// h_1s = h_1(p_1, T_s) with dh_1s/dp_1 = (dh_1/dp)_T + c_p1 dT_s/dp_1 and dh_1s/dp_2 =
/// c_p1 dT_s/dp_2 (likewise h_2s), sigma(T_s) by IAPWS R1-76. T0 is the Newton start.
template <class S, GibbsPhase L, GibbsPhase V>
[[nodiscard]] saturation_point<S> saturation(const L& liquid, const V& vapour, const S& p1, const S& p2, real T0,
                                             saturation_solution* out = nullptr) {
  const saturation_solution z = solve_saturation(liquid, vapour, value(p1), value(p2), T0);
  saturation_point<S> sp;
  sp.T = lift2(z.T, z.dT_dp1, z.dT_dp2, p1, p2);
  const real cp1 = z.liquid.cp(z.T), cp2 = z.vapour.cp(z.T);
  sp.h1 = lift2(z.liquid.h(z.T), z.liquid.h_p(z.T) + cp1 * z.dT_dp1, cp1 * z.dT_dp2, p1, p2);
  sp.h2 = lift2(z.vapour.h(z.T), cp2 * z.dT_dp1, z.vapour.h_p(z.T) + cp2 * z.dT_dp2, p1, p2);
  sp.sigma = surface_tension(sp.T);
  if (out) *out = z;
  return sp;
}

}  // namespace stdg::closures
