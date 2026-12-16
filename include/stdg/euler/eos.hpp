#pragma once
// Equation-of-state interface for the single-phase Euler kernels. Owner: WP L1-A (issue #38).
//
// Natural variables are density rho and specific internal energy e, because the
// conservative unknowns give (rho, e) directly (rho = q0/A, e = q2/q0 - u^2/2) and the L2
// surrogate candidate (A) s(rho, e) of PLAN.md D4 lives in the same variables. An EOS
// supplies p(rho, e) with its first and second partial derivatives (eos_point); the sound
// speed and every thermodynamic factor of the fluctuations and their Jacobians follow from
// these by exact algebra (`thermo` below). The inverse e(rho, p) is needed only to build
// conservative states from primitive data (initial/boundary data, tests).
//
//   c^2 = (dp/drho)_s = p_rho + p p_e / rho^2,
//   kappa := d(rho e)/drho |_p = e - rho p_rho / p_e,   eps := d(rho e)/dp |_rho = rho / p_e.
//
// Implementations: ideal gas and stiffened gas (O. Le Metayer, J. Massoni, R. Saurel,
// "Elaborating equations of state of a liquid and its vapor for two-phase flow models",
// Int. J. Therm. Sci. 43 (2004) 265-276, in the form p = (gamma-1) rho (e - q) - gamma p_inf).

#include <concepts>

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"

namespace stdg::euler {

/// p(rho, e) and its partial derivatives up to second order.
struct eos_point {
  real p = 0;
  real p_rho = 0;    ///< (dp/drho)_e
  real p_e = 0;      ///< (dp/de)_rho
  real p_rhorho = 0;
  real p_rhoe = 0;
  real p_ee = 0;
};

/// EOS concept: pressure with partial derivatives in (rho, e), and the inverse e(rho, p).
template <class E>
concept Eos = requires(const E& eos, real rho, real e, real p) {
  { eos.pressure(rho, e) } -> std::same_as<eos_point>;
  { eos.internal_energy(rho, p) } -> std::convertible_to<real>;
};

/// Ideal gas p = (gamma - 1) rho e.
struct ideal_gas {
  real gamma = 1.4;

  [[nodiscard]] eos_point pressure(real rho, real e) const noexcept {
    const real g1 = gamma - 1;
    return {g1 * rho * e, g1 * e, g1 * rho, 0, g1, 0};
  }
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept { return p / ((gamma - 1) * rho); }
};

/// Stiffened gas p = (gamma - 1) rho (e - q) - gamma p_inf.
struct stiffened_gas {
  real gamma = 4.4;
  real p_inf = 6.0e8;
  real q = 0;  ///< reference energy

  [[nodiscard]] eos_point pressure(real rho, real e) const noexcept {
    const real g1 = gamma - 1;
    return {g1 * rho * (e - q) - gamma * p_inf, g1 * (e - q), g1 * rho, 0, g1, 0};
  }
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept {
    return (p + gamma * p_inf) / ((gamma - 1) * rho) + q;
  }
};

static_assert(Eos<ideal_gas>);
static_assert(Eos<stiffened_gas>);

/// Thermodynamic quantities at (rho, e) as T (real, or dual carrying exact derivatives).
template <class T>
struct thermo_state {
  T p, p_rho, p_e;  ///< pressure and its first partials in (rho, e)
  T c2;             ///< squared sound speed
  T kappa;          ///< d(rho e)/drho at constant p
  T eps;            ///< d(rho e)/dp at constant rho
};

/// Evaluate the EOS at (rho, e) and propagate derivatives through the analytic partials.
template <class T, Eos E>
[[nodiscard]] thermo_state<T> thermo(const E& eos, const T& rho, const T& e) {
  const eos_point P = eos.pressure(value(rho), value(e));
  thermo_state<T> s{};
  s.p = chain2(P.p, P.p_rho, P.p_e, rho, e);
  s.p_rho = chain2(P.p_rho, P.p_rhorho, P.p_rhoe, rho, e);
  s.p_e = chain2(P.p_e, P.p_rhoe, P.p_ee, rho, e);
  s.c2 = s.p_rho + s.p * s.p_e / (rho * rho);
  s.kappa = e - rho * s.p_rho / s.p_e;
  s.eps = rho / s.p_e;
  return s;
}

}  // namespace stdg::euler
