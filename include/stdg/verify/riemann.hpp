#pragma once
// Exact Riemann solver for the 1D Euler equations (constant area; quasi-1D with A' = 0),
// stiffened or ideal gas with a possibly different EOS on each side, including vacuum
// (WP L1-V). Header-only.
//
// Method: Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics", 3rd ed.,
// Springer (2009), Ch. 4 (pressure function f_K, star-region relations, sampling of the
// wave pattern, vacuum treatment), written in the shifted pressure P = p + p_inf so that
// the formulas for an ideal gas apply to a stiffened gas with gamma_K, p_inf,K per side
// (for compressible liquids see M.J. Ivings, D.M. Causon, E.F. Toro, "On Riemann solvers for
// compressible liquids", Int. J. Numer. Meth. Fluids 28 (1998) 395-418). Unknown p* solves  f_L(p*) + f_R(p*) + u_R - u_L = 0 by a
// safeguarded Newton iteration (f_K is increasing and concave) to near machine precision.
//
// Vacuum: if the 1-rarefaction and 3-rarefaction cannot reach a common positive shifted
// pressure, the solution has a vacuum region. It is supported when both sides share p_inf
// (otherwise the cavitation pressure is not unique and contract_violation is thrown).
// Initial vacuum on one or both sides is rho = 0 on that side.

#include <algorithm>
#include <cmath>
#include <limits>

#include "stdg/core.hpp"
#include "stdg/verify/eos.hpp"

namespace stdg::verify {

enum class WaveKind { shock, rarefaction, none };

class ExactRiemann {
public:
  /// Left state (rho_L, u_L, p_L) with EOS eos_l, right state likewise.
  ExactRiemann(const Primitive& left, const StiffenedGas& eos_l, const Primitive& right,
               const StiffenedGas& eos_r)
      : wl_(left), wr_(right), el_(eos_l), er_(eos_r) {
    expects(left.rho >= 0 && right.rho >= 0, "ExactRiemann: negative density");
    solve();
  }
  /// Same EOS on both sides.
  ExactRiemann(const Primitive& left, const Primitive& right, const StiffenedGas& eos)
      : ExactRiemann(left, eos, right, eos) {}

  [[nodiscard]] bool has_vacuum() const noexcept { return vacuum_; }
  /// Star-region pressure and velocity (meaningless if has_vacuum()).
  [[nodiscard]] real p_star() const noexcept { return ps_; }
  [[nodiscard]] real u_star() const noexcept { return us_; }
  [[nodiscard]] real rho_star_left() const noexcept { return rsl_; }
  [[nodiscard]] real rho_star_right() const noexcept { return rsr_; }
  [[nodiscard]] WaveKind left_wave() const noexcept { return kl_; }
  [[nodiscard]] WaveKind right_wave() const noexcept { return kr_; }

  /// Self-similar solution at xi = (x - x0)/t.
  [[nodiscard]] Primitive sample(real xi) const noexcept {
    if (vacuum_) return sample_vacuum(xi);
    return xi <= us_ ? sample_left(xi) : sample_right(xi);
  }

  /// Pressure function f_K(p) of Toro, Ch. 4, in shifted form, K = left or right.
  [[nodiscard]] static real pressure_function(real p, const Primitive& w, const StiffenedGas& eos) noexcept {
    const real g = eos.gamma;
    const real PK = w.p + eos.pinf;
    const real P = p + eos.pinf;
    if (P > PK) {
      const real A = 2 / ((g + 1) * w.rho);
      const real B = (g - 1) / (g + 1) * PK;
      return (P - PK) * std::sqrt(A / (P + B));
    }
    const real a = eos.sound_speed(w.rho, w.p);
    return 2 * a / (g - 1) * (std::pow(P / PK, (g - 1) / (2 * g)) - 1);
  }
  [[nodiscard]] static real pressure_function_derivative(real p, const Primitive& w,
                                                         const StiffenedGas& eos) noexcept {
    const real g = eos.gamma;
    const real PK = w.p + eos.pinf;
    const real P = p + eos.pinf;
    if (P > PK) {
      const real A = 2 / ((g + 1) * w.rho);
      const real B = (g - 1) / (g + 1) * PK;
      return std::sqrt(A / (B + P)) * (1 - (P - PK) / (2 * (B + P)));
    }
    const real a = eos.sound_speed(w.rho, w.p);
    return 1 / (w.rho * a) * std::pow(P / PK, -(g + 1) / (2 * g));
  }

private:
  Primitive wl_, wr_;
  StiffenedGas el_, er_;
  bool vacuum_ = false;
  real ps_ = 0, us_ = 0, rsl_ = 0, rsr_ = 0;
  WaveKind kl_ = WaveKind::none, kr_ = WaveKind::none;

  [[nodiscard]] real g_of(real p) const noexcept {
    return pressure_function(p, wl_, el_) + pressure_function(p, wr_, er_) + wr_.u - wl_.u;
  }
  [[nodiscard]] real dg_of(real p) const noexcept {
    return pressure_function_derivative(p, wl_, el_) + pressure_function_derivative(p, wr_, er_);
  }

  void solve() {
    const bool lvac = wl_.rho == 0, rvac = wr_.rho == 0;
    if (lvac || rvac) {
      vacuum_ = true;
      return;
    }
    // lowest admissible pressure: both shifted pressures positive.
    const real plo = std::max(-el_.pinf, -er_.pinf);
    // Vacuum generation: g(plo^+) >= 0 means the rarefactions cannot meet at P > 0.
    const real glo = g_of(plo);
    if (glo >= 0) {
      expects(el_.pinf == er_.pinf, "ExactRiemann: vacuum with different p_inf is not supported");
      vacuum_ = true;
      return;
    }
    const real PL = wl_.p + el_.pinf, PR = wr_.p + er_.pinf;
    // Initial guess: mean pressure, clamped to the admissible range.
    real p = std::max(0.5 * (wl_.p + wr_.p), plo + 1e-6 * (PL + PR));
    // Bracket [lo, hi] with g(lo) < 0 < g(hi); g increasing.
    real lo = plo, hi = std::max(p, plo + 1e-9);
    while (g_of(hi) < 0) {
      hi = plo + 2 * (hi - plo) + 1e-12;
      expects(std::isfinite(hi), "ExactRiemann: failed to bracket p*");
    }
    p = std::clamp(p, lo, hi);
    for (int it = 0; it < 200; ++it) {
      const real gp = g_of(p);
      if (gp < 0) lo = p; else hi = p;
      const real dg = dg_of(p);
      real pn = p - gp / dg;
      if (!(pn > lo && pn < hi) || !std::isfinite(pn)) pn = 0.5 * (lo + hi);
      if (std::abs(pn - p) <= 4 * std::numeric_limits<real>::epsilon() * std::abs(pn) + 1e-300) {
        p = pn;
        break;
      }
      p = pn;
    }
    ps_ = p;
    us_ = 0.5 * (wl_.u + wr_.u) + 0.5 * (pressure_function(p, wr_, er_) - pressure_function(p, wl_, el_));
    const real PS_L = ps_ + el_.pinf, PS_R = ps_ + er_.pinf;
    kl_ = PS_L > PL ? WaveKind::shock : WaveKind::rarefaction;
    kr_ = PS_R > PR ? WaveKind::shock : WaveKind::rarefaction;
    rsl_ = star_density(PS_L / PL, wl_.rho, el_.gamma, kl_);
    rsr_ = star_density(PS_R / PR, wr_.rho, er_.gamma, kr_);
  }

  static real star_density(real ratio, real rho, real g, WaveKind k) noexcept {
    if (k == WaveKind::shock) {
      const real m = (g - 1) / (g + 1);
      return rho * (ratio + m) / (m * ratio + 1);
    }
    return rho * std::pow(ratio, 1 / g);
  }

  [[nodiscard]] Primitive sample_left(real S) const noexcept {
    const real g = el_.gamma;
    const real PL = wl_.p + el_.pinf, PS = ps_ + el_.pinf;
    const real aL = el_.sound_speed(wl_.rho, wl_.p);
    if (kl_ == WaveKind::shock) {
      const real SL = wl_.u - aL * std::sqrt((g + 1) / (2 * g) * PS / PL + (g - 1) / (2 * g));
      return S <= SL ? wl_ : Primitive{rsl_, us_, ps_};
    }
    const real SH = wl_.u - aL;
    const real aSL = aL * std::pow(PS / PL, (g - 1) / (2 * g));
    const real ST = us_ - aSL;
    if (S <= SH) return wl_;
    if (S >= ST) return Primitive{rsl_, us_, ps_};
    const real u = 2 / (g + 1) * (aL + 0.5 * (g - 1) * wl_.u + S);
    const real c = 2 / (g + 1) * (aL + 0.5 * (g - 1) * (wl_.u - S));
    return Primitive{wl_.rho * std::pow(c / aL, 2 / (g - 1)), u,
                     PL * std::pow(c / aL, 2 * g / (g - 1)) - el_.pinf};
  }

  [[nodiscard]] Primitive sample_right(real S) const noexcept {
    const real g = er_.gamma;
    const real PR = wr_.p + er_.pinf, PS = ps_ + er_.pinf;
    const real aR = er_.sound_speed(wr_.rho, wr_.p);
    if (kr_ == WaveKind::shock) {
      const real SR = wr_.u + aR * std::sqrt((g + 1) / (2 * g) * PS / PR + (g - 1) / (2 * g));
      return S >= SR ? wr_ : Primitive{rsr_, us_, ps_};
    }
    const real SH = wr_.u + aR;
    const real aSR = aR * std::pow(PS / PR, (g - 1) / (2 * g));
    const real ST = us_ + aSR;
    if (S >= SH) return wr_;
    if (S <= ST) return Primitive{rsr_, us_, ps_};
    const real u = 2 / (g + 1) * (-aR + 0.5 * (g - 1) * wr_.u + S);
    const real c = 2 / (g + 1) * (aR - 0.5 * (g - 1) * (wr_.u - S));
    return Primitive{wr_.rho * std::pow(c / aR, 2 / (g - 1)), u,
                     PR * std::pow(c / aR, 2 * g / (g - 1)) - er_.pinf};
  }

  [[nodiscard]] Primitive sample_vacuum(real S) const noexcept {
    const bool lvac = wl_.rho == 0, rvac = wr_.rho == 0;
    const real pinf = lvac ? er_.pinf : el_.pinf;
    const Primitive vac{0, 0, -pinf};
    if (lvac && rvac) return vac;
    if (lvac) {  // right rarefaction into vacuum
      const real g = er_.gamma;
      const real aR = er_.sound_speed(wr_.rho, wr_.p);
      const real SH = wr_.u + aR, ST = wr_.u - 2 * aR / (g - 1);
      if (S >= SH) return wr_;
      if (S <= ST) return vac;
      const real PR = wr_.p + er_.pinf;
      const real u = 2 / (g + 1) * (-aR + 0.5 * (g - 1) * wr_.u + S);
      const real c = 2 / (g + 1) * (aR - 0.5 * (g - 1) * (wr_.u - S));
      return Primitive{wr_.rho * std::pow(c / aR, 2 / (g - 1)), u,
                       PR * std::pow(c / aR, 2 * g / (g - 1)) - er_.pinf};
    }
    if (rvac) {  // left rarefaction into vacuum
      const real g = el_.gamma;
      const real aL = el_.sound_speed(wl_.rho, wl_.p);
      const real SH = wl_.u - aL, ST = wl_.u + 2 * aL / (g - 1);
      if (S <= SH) return wl_;
      if (S >= ST) return vac;
      const real PL = wl_.p + el_.pinf;
      const real u = 2 / (g + 1) * (aL + 0.5 * (g - 1) * wl_.u + S);
      const real c = 2 / (g + 1) * (aL + 0.5 * (g - 1) * (wl_.u - S));
      return Primitive{wl_.rho * std::pow(c / aL, 2 / (g - 1)), u,
                       PL * std::pow(c / aL, 2 * g / (g - 1)) - el_.pinf};
    }
    // vacuum generated by two receding rarefactions (same p_inf, gamma may differ per side)
    const real gl = el_.gamma, gr = er_.gamma;
    const real aL = el_.sound_speed(wl_.rho, wl_.p), aR = er_.sound_speed(wr_.rho, wr_.p);
    const real SHL = wl_.u - aL, STL = wl_.u + 2 * aL / (gl - 1);
    const real SHR = wr_.u + aR, STR = wr_.u - 2 * aR / (gr - 1);
    if (S <= SHL) return wl_;
    if (S >= SHR) return wr_;
    if (S < STL) {
      const real PL = wl_.p + el_.pinf;
      const real u = 2 / (gl + 1) * (aL + 0.5 * (gl - 1) * wl_.u + S);
      const real c = 2 / (gl + 1) * (aL + 0.5 * (gl - 1) * (wl_.u - S));
      return Primitive{wl_.rho * std::pow(c / aL, 2 / (gl - 1)), u,
                       PL * std::pow(c / aL, 2 * gl / (gl - 1)) - el_.pinf};
    }
    if (S > STR) {
      const real PR = wr_.p + er_.pinf;
      const real u = 2 / (gr + 1) * (-aR + 0.5 * (gr - 1) * wr_.u + S);
      const real c = 2 / (gr + 1) * (aR - 0.5 * (gr - 1) * (wr_.u - S));
      return Primitive{wr_.rho * std::pow(c / aR, 2 / (gr - 1)), u,
                       PR * std::pow(c / aR, 2 * gr / (gr - 1)) - er_.pinf};
    }
    return vac;
  }
};

}  // namespace stdg::verify
