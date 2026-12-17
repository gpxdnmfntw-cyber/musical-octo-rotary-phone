#pragma once
// Thermodynamic maps of the junction rows (WP-JCT, issue #87; T6 Def 3.1 and §9 item 8).
//
// The port rows need, besides p(rho, e): the enthalpy h(rho, p), the density on an isentrope
// rho(p, s), the density from pressure and enthalpy rho(p, h), and the stagnation pressure
// p_0 = p(H, s). For the stiffened gas p = (gamma-1) rho (e - q) - gamma p_inf (ideal gas:
// p_inf = q = 0), the EOS of stdg::euler, all of them are closed form:
//   h - q = gamma (p + p_inf) / ((gamma-1) rho),   isentrope (p + p_inf) / rho^gamma = k,
//   p_0 + p_inf = (p + p_inf) ((H - q)/(h - q))^(gamma/(gamma-1)),   c^2 = gamma (p + p_inf)/rho.
// An EOS without closed forms (the IF97 surrogates, D4) needs a backward p(h, s), an inner
// Newton iteration or a dedicated surrogate (T6 §9 item 8); that is outside this work package.
//
// Admissibility (D19): rho > 0, c^2 > 0 (p + p_inf > 0), finite. No condition on the sign of p.

#include <cmath>

#include "stdg/core.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/jct/scalar.hpp"

namespace stdg::jct {

struct Thermo {
  real gamma = 1.4;
  real p_inf = 0;
  real q = 0;

  /// p from density and internal energy per volume rho e.
  template <class T>
  [[nodiscard]] T pressure(const T& rho, const T& rho_e) const {
    return (gamma - 1) * (rho_e - rho * q) - gamma * p_inf;
  }
  /// rho e from (rho, p).
  template <class T>
  [[nodiscard]] T rho_e(const T& rho, const T& p) const {
    return (p + gamma * p_inf) / (gamma - 1) + rho * q;
  }
  /// h from (rho, p).
  template <class T>
  [[nodiscard]] T enthalpy(const T& rho, const T& p) const {
    return gamma * (p + p_inf) / ((gamma - 1) * rho) + q;
  }
  /// rho from (p, h).
  template <class T>
  [[nodiscard]] T density_ph(const T& p, const T& h) const {
    return gamma * (p + p_inf) / ((gamma - 1) * (h - q));
  }
  /// Isentrope constant k = (p + p_inf) / rho^gamma (a function of the entropy).
  template <class T>
  [[nodiscard]] T isentrope(const T& rho, const T& p) const {
    return (p + p_inf) / pow_t(rho, gamma);
  }
  /// rho from (p, k).
  template <class T>
  [[nodiscard]] T density_pk(const T& p, const T& k) const {
    return pow_t((p + p_inf) / k, 1 / gamma);
  }
  template <class T>
  [[nodiscard]] T sound_speed2(const T& rho, const T& p) const {
    return gamma * (p + p_inf) / rho;
  }
  /// Stagnation pressure of a state with static pressure p, enthalpy h and total enthalpy H.
  template <class T>
  [[nodiscard]] T stagnation_pressure(const T& p, const T& h, const T& H) const {
    return (p + p_inf) * pow_t((H - q) / (h - q), gamma / (gamma - 1)) - p_inf;
  }
  /// D19 admissibility of (rho, p).
  template <class T>
  [[nodiscard]] bool admissible(const T& rho, const T& p) const {
    return finite_t(rho) && finite_t(p) && val(rho) > 0 && val(p) + p_inf > 0;
  }
};

[[nodiscard]] inline Thermo thermo_of(const euler::ideal_gas& e) { return {e.gamma, 0.0, 0.0}; }
[[nodiscard]] inline Thermo thermo_of(const euler::stiffened_gas& e) { return {e.gamma, e.p_inf, e.q}; }

}  // namespace stdg::jct
