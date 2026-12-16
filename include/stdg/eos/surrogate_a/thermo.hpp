#pragma once
// Thermodynamics of candidate (A): everything follows from s(rho, e) (T3 D3.1, P3.2).
// Owner: WP L2-B (issue #55).
//
//   T = 1/s_e,   p = -rho^2 s_rho / s_e,   c^2 = p_rho + p p_e / rho^2,
//   Gruneisen = p_e / rho,   c_v = -s_e^2 / s_ee,   g = e + p/rho - T s.
// Derivatives are obtained by jet arithmetic on the third-order jet of s, so that
// p carries exact partials to second order, T to second order and c^2 to first order
// (these need the third derivatives of s) with no hand-expanded formulas.

#include "stdg/eos/surrogate_a/entropy.hpp"

namespace stdg::eos::surrogate_a {

template <class X>
struct thermo_state {
  eval_status status = eval_status::invalid;
  std::size_t n_patches = 0;
  std::size_t patch = 0;
  // entropy and its partials
  X s{}, s_rho{}, s_e{}, s_rhorho{}, s_rhoe{}, s_ee{};
  X s_rhorhorho{}, s_rhorhoe{}, s_rhoee{}, s_eee{};
  // temperature
  X temperature{}, T_rho{}, T_e{}, T_rhorho{}, T_rhoe{}, T_ee{};
  // pressure
  X p{}, p_rho{}, p_e{}, p_rhorho{}, p_rhoe{}, p_ee{};
  // sound speed squared, Gruneisen, heat capacity, Gibbs energy
  X c2{}, c2_rho{}, c2_e{};
  X gruneisen{}, cv{};
  X g{}, g_rho{}, g_e{};
};

/// Full thermodynamic state at (rho, e).
template <class X>
[[nodiscard]] thermo_state<X> thermo(const table_view& tb, const X& rho, const X& e) {
  using detail::re;
  thermo_state<X> o;
  const entropy_jet_result<X> er = entropy_jet(tb, rho, e);
  o.status = er.status;
  o.n_patches = er.n_patches;
  o.patch = er.patch;
  if (er.status == eval_status::invalid) return o;
  const jet<X>& S = er.s;
  o.s = S.c[0];
  o.s_rho = S.deriv(1, 0);
  o.s_e = S.deriv(0, 1);
  o.s_rhorho = S.deriv(2, 0);
  o.s_rhoe = S.deriv(1, 1);
  o.s_ee = S.deriv(0, 2);
  o.s_rhorhorho = S.deriv(3, 0);
  o.s_rhorhoe = S.deriv(2, 1);
  o.s_rhoee = S.deriv(1, 2);
  o.s_eee = S.deriv(0, 3);

  if (!(re(o.s_e) > 0.0)) {  // T <= 0 (or NaN): not a thermodynamic state
    o.status = eval_status::invalid;
    return o;
  }
  const jet<X> Rho = jet<X>::variable(rho, 0);
  const jet<X> Sr = differentiate(S, 0);
  const jet<X> Se = differentiate(S, 1);
  const jet<X> Tj = reciprocal(Se);                         // exact to order 2
  const jet<X> Pj = -(Rho * Rho * Sr * Tj);                 // exact to order 2
  const jet<X> Pr = differentiate(Pj, 0);
  const jet<X> Pe = differentiate(Pj, 1);
  const jet<X> Cj = Pr + Pj * Pe / (Rho * Rho);             // exact to order 1

  o.temperature = Tj.c[0];
  o.T_rho = Tj.deriv(1, 0);
  o.T_e = Tj.deriv(0, 1);
  o.T_rhorho = Tj.deriv(2, 0);
  o.T_rhoe = Tj.deriv(1, 1);
  o.T_ee = Tj.deriv(0, 2);
  o.p = Pj.c[0];
  o.p_rho = Pj.deriv(1, 0);
  o.p_e = Pj.deriv(0, 1);
  o.p_rhorho = Pj.deriv(2, 0);
  o.p_rhoe = Pj.deriv(1, 1);
  o.p_ee = Pj.deriv(0, 2);
  o.c2 = Cj.c[0];
  o.c2_rho = Cj.deriv(1, 0);
  o.c2_e = Cj.deriv(0, 1);
  o.gruneisen = o.p_e / rho;
  o.cv = X(0.0) - o.s_e * o.s_e / o.s_ee;
  o.g = e + o.p / rho - o.temperature * o.s;
  o.g_rho = o.p_rho / rho - o.s * o.T_rho;
  o.g_e = o.p_e / rho - o.s * o.T_e;

  const bool finite = std::isfinite(re(o.p)) && std::isfinite(re(o.c2)) && std::isfinite(re(o.temperature));
  if (!finite || !(re(o.c2) > 0.0)) o.status = eval_status::invalid;  // hyperbolicity (T3 R3)
  return o;
}

}  // namespace stdg::eos::surrogate_a
