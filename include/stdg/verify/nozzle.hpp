#pragma once
// Steady quasi-1D isentropic nozzle flow of a stiffened/ideal gas, with optional standing
// normal shock (WP L1-V). Header-only; every root solve is converged to near machine
// precision (|dx| <= 4 eps |x|, i.e. ~1e-15 relative, well below the 1e-12 requirement).
//
// Theory (textbook quasi-1D gas dynamics, e.g. J.D. Anderson, "Modern Compressible Flow",
// 3rd ed., McGraw-Hill (2003); H.W. Liepmann & A. Roshko, "Elements of Gasdynamics", Wiley
// (1957)), written in the
// shifted pressure P = p + p_inf (stiffened gas = ideal gas in P, see eos.hpp):
//
//   A/A* = (1/M) [ 2/(g+1) (1 + (g-1)/2 M^2) ]^{(g+1)/(2(g-1))}
//   P/P0 = (1 + (g-1)/2 M^2)^{-g/(g-1)},  rho/rho0 = (1 + (g-1)/2 M^2)^{-1/(g-1)}
//   c0^2 = g P0/rho0 (constant across a shock: total enthalpy is conserved),  u = M c
//   normal shock:  M2^2 = (1 + (g-1)/2 M1^2)/(g M1^2 - (g-1)/2),  P2/P1 = 1 + 2g/(g+1)(M1^2 - 1)
//   P0 A* = const across the shock (mass flux), so  A*_2 = A* P0_1/P0_2.
//
// Gravity is absent; the quasi-1D steady states satisfy  rho u A = const,  h + u^2/2 = const,
// P rho^-g = const between shocks, which are exactly the discrete well-balancing targets of
// the area source p A' for the momentum equation.

#include <cmath>
#include <functional>
#include <limits>

#include "stdg/core.hpp"
#include "stdg/verify/eos.hpp"

namespace stdg::verify {

namespace nozzle_detail {

inline real area_ratio(real g, real M) noexcept {
  const real a = 1 + 0.5 * (g - 1) * M * M;
  return std::pow(2 / (g + 1) * a, (g + 1) / (2 * (g - 1))) / M;
}

/// Hybrid Newton/bisection on x = ln M for ln(A/A*)(M) = ln R. branch: true = subsonic.
inline real mach_from_area_ratio(real g, real R, bool subsonic) {
  expects(R >= 1 - 1e-14, "mach_from_area_ratio: A/A* < 1");
  if (R <= 1 + 1e-15) return 1;
  const real lnR = std::log(R);
  auto F = [&](real x) {
    const real M = std::exp(x);
    const real a = 1 + 0.5 * (g - 1) * M * M;
    return (g + 1) / (2 * (g - 1)) * std::log(2 / (g + 1) * a) - x - lnR;
  };
  auto dF = [&](real x) {
    const real M2 = std::exp(2 * x);
    const real a = 1 + 0.5 * (g - 1) * M2;
    return (M2 - 1) / a;  // d/dx of the above
  };
  real lo, hi;  // x brackets; F decreasing in x on x<0 (subsonic), increasing on x>0
  if (subsonic) {
    hi = 0;
    lo = -1;
    while (F(lo) < 0) lo *= 2;
  } else {
    lo = 0;
    hi = 1;
    while (F(hi) < 0) hi *= 2;
  }
  real x = 0.5 * (lo + hi);
  for (int it = 0; it < 400; ++it) {
    const real f = F(x);
    // keep the bracket: f(lo) and f(hi) have opposite signs
    const bool pos = f > 0;
    if (subsonic ? pos : !pos) lo = x; else hi = x;
    real xn = x - f / dF(x);
    if (!(xn > lo && xn < hi) || !std::isfinite(xn)) xn = 0.5 * (lo + hi);
    if (std::abs(xn - x) <= 4 * std::numeric_limits<real>::epsilon() * std::max(1.0, std::abs(xn))) {
      x = xn;
      break;
    }
    x = xn;
  }
  return std::exp(x);
}

}  // namespace nozzle_detail

/// Isentropic relations for fixed stagnation state (P0 = p0 + p_inf, rho0).
struct StagnationState {
  StiffenedGas eos;
  real p0 = 0;    ///< stagnation pressure (physical, not shifted)
  real rho0 = 0;  ///< stagnation density
  [[nodiscard]] real P0() const noexcept { return p0 + eos.pinf; }
  [[nodiscard]] real c0() const noexcept { return std::sqrt(eos.gamma * P0() / rho0); }

  /// State at Mach number M on the isentrope of the stagnation state.
  [[nodiscard]] Primitive at_mach(real M) const noexcept {
    const real g = eos.gamma;
    const real a = 1 + 0.5 * (g - 1) * M * M;
    const real P = P0() * std::pow(a, -g / (g - 1));
    const real rho = rho0 * std::pow(a, -1 / (g - 1));
    return {rho, M * std::sqrt(g * P / rho), P - eos.pinf};
  }
  /// Mach number at physical pressure p on the isentrope.
  [[nodiscard]] real mach_at_pressure(real p) const noexcept {
    const real g = eos.gamma;
    return std::sqrt(2 / (g - 1) * (std::pow(P0() / (p + eos.pinf), (g - 1) / g) - 1));
  }
};

/// Standing normal shock in the shifted-pressure ideal-gas form.
struct NormalShock {
  real M2;      ///< downstream Mach number
  real P2_P1;   ///< shifted pressure ratio
  real P02_P01; ///< stagnation (shifted) pressure ratio
  [[nodiscard]] static NormalShock from_upstream_mach(real g, real M1) noexcept {
    NormalShock s;
    s.M2 = std::sqrt((1 + 0.5 * (g - 1) * M1 * M1) / (g * M1 * M1 - 0.5 * (g - 1)));
    s.P2_P1 = 1 + 2 * g / (g + 1) * (M1 * M1 - 1);
    const real a1 = 1 + 0.5 * (g - 1) * M1 * M1, a2 = 1 + 0.5 * (g - 1) * s.M2 * s.M2;
    s.P02_P01 = s.P2_P1 * std::pow(a2 / a1, g / (g - 1));
    return s;
  }
};

enum class NozzleRegime { subsonic, choked_supersonic, choked_shock };

/// Exact steady flow through a nozzle of area A(s) (any callable), for the whole domain
/// [s_in, s_out] with stagnation reservoir upstream. Construct through the named factories.
class NozzleFlow {
public:
  using AreaFn = std::function<real(real)>;

  /// Unchoked flow with virtual throat area A* <= min A: subsonic everywhere.
  [[nodiscard]] static NozzleFlow subsonic(const StagnationState& st, AreaFn area, real Astar) {
    NozzleFlow f(st, std::move(area));
    f.regime_ = NozzleRegime::subsonic;
    f.astar_ = Astar;
    return f;
  }
  /// Choked flow, subsonic upstream of the throat s_t (minimum area), supersonic downstream.
  [[nodiscard]] static NozzleFlow choked(const StagnationState& st, AreaFn area, real s_throat) {
    NozzleFlow f(st, std::move(area));
    f.regime_ = NozzleRegime::choked_supersonic;
    f.s_t_ = s_throat;
    f.astar_ = f.area_(s_throat);
    return f;
  }
  /// Choked flow with a standing normal shock at s_shock > s_throat.
  [[nodiscard]] static NozzleFlow choked_with_shock(const StagnationState& st, AreaFn area,
                                                    real s_throat, real s_shock) {
    NozzleFlow f(st, std::move(area));
    f.regime_ = NozzleRegime::choked_shock;
    f.s_t_ = s_throat;
    f.s_sh_ = s_shock;
    f.astar_ = f.area_(s_throat);
    f.setup_shock();
    return f;
  }
  /// Flow determined by the back pressure p_b at the exit s_out (throat at s_throat):
  ///   p_b >= p_choke      -> subsonic,
  ///   p_b == p_design     -> shock-free supersonic,
  ///   p_shock_exit <= p_b < p_choke -> standing shock located by root solve (|ds| ~ 1e-15 L),
  /// anything else (over/under-expanded jets, oblique shocks) is outside quasi-1D and throws.
  [[nodiscard]] static NozzleFlow from_back_pressure(const StagnationState& st, AreaFn area,
                                                     real s_throat, real s_out, real p_b) {
    const real g = st.eos.gamma;
    const real At = area(s_throat), Ae = area(s_out);
    const real Rexit = Ae / At;
    const real p_choke = st.at_mach(nozzle_detail::mach_from_area_ratio(g, Rexit, true)).p;
    const real Msup = nozzle_detail::mach_from_area_ratio(g, Rexit, false);
    const real p_design = st.at_mach(Msup).p;
    const auto sh_exit = NormalShock::from_upstream_mach(g, Msup);
    const real p_shock_exit = (sh_exit.P2_P1 * (p_design + st.eos.pinf)) - st.eos.pinf;
    if (p_b >= p_choke) {
      // exit Mach from p_b, A* = Ae / (A/A*)(Me)
      const real Me = st.mach_at_pressure(p_b);
      return subsonic(st, std::move(area), Ae / nozzle_detail::area_ratio(g, Me));
    }
    if (p_b == p_design) return choked(st, std::move(area), s_throat);
    expects(p_b >= p_shock_exit && p_b < p_choke,
            "NozzleFlow::from_back_pressure: back pressure outside the quasi-1D range");
    // exit pressure as function of shock position (decreasing with s_shock)
    auto exit_p = [&](real ssh) {
      const real M1 = nozzle_detail::mach_from_area_ratio(g, area(ssh) / At, false);
      const auto sh = NormalShock::from_upstream_mach(g, M1);
      const real A2s = At / sh.P02_P01;
      const real Me = nozzle_detail::mach_from_area_ratio(g, Ae / A2s, true);
      const real P02 = st.P0() * sh.P02_P01;
      return P02 * std::pow(1 + 0.5 * (g - 1) * Me * Me, -g / (g - 1)) - st.eos.pinf;
    };
    real lo = s_throat, hi = s_out;  // exit_p(lo+) = p_choke > p_b > exit_p(hi) = p_shock_exit
    for (int it = 0; it < 200 && hi - lo > 4 * std::numeric_limits<real>::epsilon() * std::abs(hi); ++it) {
      const real mid = 0.5 * (lo + hi);
      (exit_p(mid) > p_b ? lo : hi) = mid;
    }
    return choked_with_shock(st, std::move(area), s_throat, 0.5 * (lo + hi));
  }

  [[nodiscard]] NozzleRegime regime() const noexcept { return regime_; }
  [[nodiscard]] real throat_area() const noexcept { return astar_; }
  [[nodiscard]] real shock_position() const noexcept { return s_sh_; }
  /// Mass flow rate rho u A (constant in s).
  [[nodiscard]] real mass_flow() const noexcept {
    const real g = stag_.eos.gamma;
    return astar_ * std::sqrt(g * stag_.P0() * stag_.rho0) *
           std::pow(2 / (g + 1), (g + 1) / (2 * (g - 1)));
  }
  [[nodiscard]] const StagnationState& stagnation() const noexcept { return stag_; }

  [[nodiscard]] real mach(real s) const {
    const real g = stag_.eos.gamma;
    const real A = area_(s);
    switch (regime_) {
      case NozzleRegime::subsonic:
        return nozzle_detail::mach_from_area_ratio(g, A / astar_, true);
      case NozzleRegime::choked_supersonic:
        return nozzle_detail::mach_from_area_ratio(g, A / astar_, s <= s_t_);
      case NozzleRegime::choked_shock:
        if (s <= s_t_) return nozzle_detail::mach_from_area_ratio(g, A / astar_, true);
        if (s < s_sh_) return nozzle_detail::mach_from_area_ratio(g, A / astar_, false);
        return nozzle_detail::mach_from_area_ratio(g, A / astar2_, true);
    }
    return 0;
  }

  [[nodiscard]] Primitive state(real s) const {
    const real M = mach(s);
    if (regime_ == NozzleRegime::choked_shock && s >= s_sh_) {
      StagnationState st2 = stag_;
      st2.p0 = P02_ - stag_.eos.pinf;
      st2.rho0 = rho02_;
      return st2.at_mach(M);
    }
    return stag_.at_mach(M);
  }

private:
  NozzleFlow(const StagnationState& st, AreaFn area) : stag_(st), area_(std::move(area)) {}

  void setup_shock() {
    const real g = stag_.eos.gamma;
    const real M1 = nozzle_detail::mach_from_area_ratio(g, area_(s_sh_) / astar_, false);
    const auto sh = NormalShock::from_upstream_mach(g, M1);
    P02_ = stag_.P0() * sh.P02_P01;
    astar2_ = astar_ / sh.P02_P01;
    rho02_ = g * P02_ / (stag_.c0() * stag_.c0());
  }

  StagnationState stag_;
  AreaFn area_;
  NozzleRegime regime_ = NozzleRegime::subsonic;
  real astar_ = 0, s_t_ = 0, s_sh_ = std::numeric_limits<real>::quiet_NaN();
  real astar2_ = 0, P02_ = 0, rho02_ = 0;
};

/// Smooth symmetric converging-diverging area A(s) = A_t (1 + (r - 1) (2 s/L - 1)^2) on
/// [0, L] with minimum A_t at s = L/2 and inlet/outlet area r A_t.
struct QuadraticNozzleArea {
  real L = 1, At = 1, r = 2;
  [[nodiscard]] real operator()(real s) const noexcept {
    const real z = 2 * s / L - 1;
    return At * (1 + (r - 1) * z * z);
  }
  [[nodiscard]] real derivative(real s) const noexcept {
    const real z = 2 * s / L - 1;
    return At * (r - 1) * 4 * z / L;
  }
  [[nodiscard]] real throat() const noexcept { return 0.5 * L; }
};

}  // namespace stdg::verify
