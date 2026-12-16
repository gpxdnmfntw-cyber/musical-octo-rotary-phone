#pragma once
// Stiffened-gas equation of state and primitive-state helper for the L1 verification
// references (WP L1-V). Header-only, standard library only.
//
//   p = (gamma - 1) rho (e - q) - gamma p_inf,  i.e.  e = (p + gamma p_inf)/((gamma-1) rho) + q,
//   c^2 = gamma (p + p_inf)/rho,  h = e + p/rho = gamma (p + p_inf)/((gamma-1) rho) + q.
//
// Ideal gas: p_inf = q = 0. With the shifted pressure P = p + p_inf the Euler dynamics of a
// stiffened gas is that of an ideal gas with the same gamma (the q term is a constant added
// to the energy), which is what all references in this directory exploit.
// Reference: O. Le Metayer, J. Massoni, R. Saurel, "Elaboration des lois d'etat d'un liquide
// et de sa vapeur pour les modeles d'ecoulements diphasiques", Int. J. Therm. Sci. 43 (2004)
// 265-276, doi:10.1016/j.ijthermalsci.2003.09.002 (stiffened-gas parameters of water).

#include <cmath>

#include "stdg/core.hpp"

namespace stdg::verify {

struct StiffenedGas {
  real gamma = 1.4;
  real pinf = 0;
  real q = 0;

  [[nodiscard]] static constexpr StiffenedGas ideal(real gamma) noexcept { return {gamma, 0, 0}; }

  /// Pressure from density and specific internal energy.
  [[nodiscard]] constexpr real pressure(real rho, real e) const noexcept {
    return (gamma - 1) * rho * (e - q) - gamma * pinf;
  }
  /// Specific internal energy from density and pressure.
  [[nodiscard]] constexpr real energy(real rho, real p) const noexcept {
    return (p + gamma * pinf) / ((gamma - 1) * rho) + q;
  }
  [[nodiscard]] real sound_speed(real rho, real p) const noexcept {
    return std::sqrt(gamma * (p + pinf) / rho);
  }
  /// Specific entropy-like function  (p + pinf)/rho^gamma (constant on isentropes).
  [[nodiscard]] real adiabat(real rho, real p) const noexcept {
    return (p + pinf) / std::pow(rho, gamma);
  }
  friend constexpr bool operator==(const StiffenedGas&, const StiffenedGas&) = default;
};

/// Primitive state of the single-phase flow.
struct Primitive {
  real rho = 0;
  real u = 0;
  real p = 0;
};

/// Total energy density rho E = rho e + rho u^2 / 2.
[[nodiscard]] constexpr real total_energy_density(const StiffenedGas& eos, const Primitive& w) noexcept {
  return w.rho * eos.energy(w.rho, w.p) + 0.5 * w.rho * w.u * w.u;
}

}  // namespace stdg::verify
