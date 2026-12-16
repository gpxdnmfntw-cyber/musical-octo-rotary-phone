#pragma once
// Exact linear-acoustic references for quasi-1D ducts with area change (WP L1-V).
//
// Linearising quasi-1D Euler about rest (rho0, p0, c0) gives (Webster horn equation)
//   p'_t + rho0 c0^2 (u'_s + (A'/A) u') = 0,   rho0 u'_t + p'_s = 0.
//
// 1. Area step: A = A1 (s < 0), A2 (s > 0), continuity of p' and of A u' at s = 0
//    (zero-Mach limit of the stationary path-conservative jump condition). A right-going
//    pulse p' = F(t - s/c0) from region 1 gives
//      s < 0: p' = F(t - s/c0) + R F(t + s/c0),  u' = [F(t - s/c0) - R F(t + s/c0)]/(rho0 c0),
//      s > 0: p' = T F(t - s/c0),                u' = T F(t - s/c0)/(rho0 c0),
//      R = (A1 - A2)/(A1 + A2),  T = 1 + R = 2 A1/(A1 + A2)
//    (acoustic impedance Z = rho0 c0/A: R = (Z2 - Z1)/(Z2 + Z1)). The formulas are derived
//    here and verified by the tests through the PDE and the two interface conditions.
//
// 2. Conical duct A = A0 (s/s0)^2, s > 0: exact spherical waves p' = [F(t - s/c0) +
//    G(t + s/c0)]/s with u' from the momentum equation:
//      outgoing:  u' = [F(tau)/(c0 s) + I_F(tau)/s^2]/rho0,       tau = t - s/c0, I_F' = F,
//      incoming:  u' = [-G(sig)/(c0 s) + I_G(sig)/s^2]/rho0,      sig = t + s/c0, I_G' = G.
//
// 3. Standing grid mode in a constant-area periodic duct (velocity "sawtooth" at rest):
//    u' = U cos(k s) cos(w t), p' = rho0 c0 U sin(k s) sin(w t), w = c0 k. The discrete
//    acoustic energy  E = int A (rho0 u'^2/2 + p'^2/(2 rho0 c0^2)) ds  is exactly constant
//    (= A rho0 U^2 L/4 over an integer number of wavelengths): any energy-stable scheme
//    satisfies E_h(t) <= E(0), and a dissipative one decays.
//
// Both 1. and 2. use a Gaussian pulse F(tau) = a exp(-((tau - tau0)/w)^2); its antiderivative with
// I(-inf) = 0 is a w sqrt(pi)/2 (1 + erf((tau - tau0)/w)).

#include <cmath>
#include <numbers>

#include "stdg/core.hpp"

namespace stdg::verify {

struct GaussianPulse {
  real amplitude = 1, center = 0, width = 1;
  [[nodiscard]] real value(real tau) const noexcept {
    const real z = (tau - center) / width;
    return amplitude * std::exp(-z * z);
  }
  [[nodiscard]] real integral(real tau) const noexcept {
    return amplitude * width * std::sqrt(std::numbers::pi_v<real>) / 2 *
           (1 + std::erf((tau - center) / width));
  }
};

struct AcousticPerturbation {
  real p = 0;  ///< pressure perturbation
  real u = 0;  ///< velocity perturbation
};

/// Area step at s = 0 with an incident right-going pulse from region 1 (s < 0).
struct AcousticAreaStep {
  real rho0, c0, A1, A2;
  GaussianPulse pulse;
  [[nodiscard]] real reflection() const noexcept { return (A1 - A2) / (A1 + A2); }
  [[nodiscard]] real transmission() const noexcept { return 2 * A1 / (A1 + A2); }
  [[nodiscard]] AcousticPerturbation at(real s, real t) const noexcept {
    const real R = reflection(), T = transmission(), Z = rho0 * c0;
    if (s < 0) {
      const real fi = pulse.value(t - s / c0), fr = pulse.value(t + s / c0);
      return {fi + R * fr, (fi - R * fr) / Z};
    }
    const real ft = T * pulse.value(t - s / c0);
    return {ft, ft / Z};
  }
};

/// Conical duct A = A0 (s/s0)^2, s > 0: outgoing pulse F and (optionally) incoming pulse G.
struct AcousticCone {
  real rho0, c0, A0, s0;
  GaussianPulse outgoing;
  GaussianPulse incoming{0, 0, 1};
  [[nodiscard]] real area(real s) const noexcept { return A0 * (s / s0) * (s / s0); }
  [[nodiscard]] AcousticPerturbation at(real s, real t) const noexcept {
    const real tau = t - s / c0, sig = t + s / c0;
    const real p = (outgoing.value(tau) + incoming.value(sig)) / s;
    const real u = ((outgoing.value(tau) / (c0 * s) + outgoing.integral(tau) / (s * s)) +
                    (-incoming.value(sig) / (c0 * s) + incoming.integral(sig) / (s * s))) / rho0;
    return {p, u};
  }
};

/// Standing acoustic mode of wavenumber k = 2 pi m / L (m integer) in a periodic duct of
/// length L and constant area A, starting from u' = U cos(k s), p' = 0.
struct AcousticStandingMode {
  real rho0, c0, A, L, U;
  int m;  ///< number of wavelengths in the domain (m = n_cells/2 gives the grid-scale sawtooth)
  [[nodiscard]] real wavenumber() const noexcept {
    return 2 * std::numbers::pi_v<real> * static_cast<real>(m) / L;
  }
  [[nodiscard]] AcousticPerturbation at(real s, real t) const noexcept {
    const real k = wavenumber(), w = c0 * k;
    return {rho0 * c0 * U * std::sin(k * s) * std::sin(w * t), U * std::cos(k * s) * std::cos(w * t)};
  }
  /// Conserved acoustic energy (exact solution), constant in time.
  [[nodiscard]] real energy() const noexcept { return A * rho0 * U * U * L / 4; }
  /// Acoustic energy of arbitrary perturbation fields sampled at equispaced points s_i (rule:
  /// trapezoid on the periodic grid, exact for the trigonometric polynomials above).
  [[nodiscard]] real energy_density(const AcousticPerturbation& w) const noexcept {
    return A * (0.5 * rho0 * w.u * w.u + w.p * w.p / (2 * rho0 * c0 * c0));
  }
};

}  // namespace stdg::verify
