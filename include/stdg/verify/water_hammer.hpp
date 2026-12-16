#pragma once
// Instantaneous valve closure ("water hammer") in a constant-area pipe, exact solution
// (WP L1-V). The valve at s = 0 closes at t = 0 on liquid flowing toward it with speed u0
// in a pipe s > 0 (velocity -u0). By symmetry the solution for s > 0 is the right half of
// the Riemann problem  (rho, +u0, p) | (rho, -u0, p)  (mirror image across the wall): a
// shock front moves into the pipe at speed S = rho u0/(rho* - rho), behind which the fluid
// is at rest (u = 0) at pressure p*. The acoustic (Joukowsky) limit is
//   p* - p = rho c u0   (the classical Joukowsky relation), with nonlinear correction
//   (p* - p)/(rho c u0) = 1 + (gamma + 1)/4 M + O(M^2),  M = u0/c,
// in the shifted-pressure ideal-gas form of the stiffened gas. Typical liquid case in the
// L1 gates: M = 6e-4 (water, u0 ~ 0.9 m/s).

#include <cmath>

#include "stdg/core.hpp"
#include "stdg/verify/eos.hpp"
#include "stdg/verify/riemann.hpp"

namespace stdg::verify {

class WaterHammer {
public:
  WaterHammer(const StiffenedGas& eos, real rho, real p, real u0)
      : eos_(eos), w0_{rho, -u0, p}, rp_({rho, u0, p}, {rho, -u0, p}, eos) {}

  [[nodiscard]] real sound_speed() const noexcept { return eos_.sound_speed(w0_.rho, w0_.p); }
  [[nodiscard]] real mach() const noexcept { return -w0_.u / sound_speed(); }
  /// Joukowsky acoustic pressure rise rho c u0.
  [[nodiscard]] real joukowsky_dp() const noexcept { return w0_.rho * sound_speed() * -w0_.u; }
  /// Exact nonlinear pressure rise p* - p.
  [[nodiscard]] real exact_dp() const noexcept { return rp_.p_star() - w0_.p; }
  /// Front speed S = rho u0/(rho* - rho) (mass conservation across the front, u* = 0).
  [[nodiscard]] real front_speed() const noexcept {
    return w0_.rho * -w0_.u / (rp_.rho_star_right() - w0_.rho);
  }
  /// Exact state at (s, t), s >= 0, t > 0.
  [[nodiscard]] Primitive state(real s, real t) const noexcept { return rp_.sample(s / t); }
  [[nodiscard]] const Primitive& initial() const noexcept { return w0_; }

private:
  StiffenedGas eos_;
  Primitive w0_;
  ExactRiemann rp_;
};

}  // namespace stdg::verify
