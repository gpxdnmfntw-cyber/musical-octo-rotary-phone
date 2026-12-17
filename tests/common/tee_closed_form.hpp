#pragma once
// Closed form of the junction relations of the T-junction and the two-junction manifold of
// test_jct_split (WP-JCT, issue #87; T6 §3, §6.4, Prop 3.3), shared by tests/jct/test_jct_split
// and tests/steady/test_network_steady (ADR 0085 §3: one header, issue #179).
//
// Frictionless pipes of constant area carry uniform states, so the steady state is the solution
// of the junction relations alone: isentropic inflow from the reservoir stagnation state (D18
// open end), stagnation pressure minus the form loss on each port equals p_J (T6 Def 3.1 (M), a
// node at rest), adiabatic mixing (H continuous), mass balance, and subsonic outlets at their
// static pressure. Closed-form ideal-gas thermodynamics (gamma = 1.4, R = 287 J/(kg K)), nested
// bisection, independent of the junction code. test_jct_split states these for direct junctions
// (V = 0); with a volume node at rest the same relations hold at the root (h_J = H, p_J the
// node pressure).

#include <cmath>
#include <functional>
#include <map>
#include <string>

#include "stdg/core.hpp"

namespace stdg::tee_closed_form {

inline constexpr real gam = 1.4, Rgas = 287.0, cp = gam / (gam - 1) * Rgas;
inline constexpr real ex = gam / (gam - 1);

/// Root of a monotone f on [a, b] (f(a), f(b) of opposite signs) to the last bit.
inline real bisect(const std::function<real(real)>& f, real a, real b) {
  real fa = f(a);
  for (int it = 0; it < 400; ++it) {
    const real m = 0.5 * (a + b);
    if (m <= a || m >= b) break;
    const real fm = f(m);
    if ((fm > 0) == (fa > 0)) {
      a = m;
      fa = fm;
    } else {
      b = m;
    }
  }
  return 0.5 * (a + b);
}

struct Uniform {
  real rho, u, p;
};

/// Outflow from a node (p_J, H) through a port with loss k into a pipe that discharges at
/// static pressure p_out: p_out (H/h)^ex = p_J - k rho u^2/2, h = H - u^2/2.
inline Uniform branch_to_outlet(real pJ, real H, real k, real p_out) {
  auto f = [&](real u) {
    const real h = H - 0.5 * u * u, rho = ex * p_out / h;
    return p_out * std::pow(H / h, ex) - pJ + 0.5 * k * rho * u * u;
  };
  const real us = std::sqrt(2 * (gam - 1) * H / (gam + 1));
  const real u = bisect(f, 0.0, us);
  const real h = H - 0.5 * u * u;
  return {ex * p_out / h, u, p_out};
}

/// Outflow from a node (p_J, H) through a port with loss k into a pipe of area A carrying
/// the mass flow m (subsonic): A rho u = m and p (H/h)^ex = p_J - k rho u^2/2.
inline Uniform branch_with_mass(real pJ, real H, real k, real A, real m) {
  auto state = [&](real u) {
    const real h = H - 0.5 * u * u, rho = m / (A * u);
    return Uniform{rho, u, rho * h / ex};
  };
  auto f = [&](real u) {
    const auto s = state(u);
    const real h = H - 0.5 * u * u;
    return s.p * std::pow(H / h, ex) - pJ + 0.5 * k * s.rho * u * u;
  };
  const real us = std::sqrt(2 * (gam - 1) * H / (gam + 1));
  return state(bisect(f, 1e-9 * us, us));
}

/// Isentropic inflow from the reservoir stagnation state (p_R, H) at velocity u.
inline Uniform from_reservoir(real pR, real H, real u) {
  const real h = H - 0.5 * u * u, p = pR * std::pow(h / H, ex);
  return {ex * p / h, u, p};
}

/// Stagnation pressure of a uniform state at stagnation enthalpy H.
inline real p0_of(const Uniform& s, real H) {
  const real h = H - 0.5 * s.u * s.u;
  return s.p * std::pow(H / h, ex);
}

struct ClosedForm {
  std::map<std::string, Uniform> pipe;
  std::map<std::string, real> pJ;
  real H = 0;
};

/// T-junction: R (1.05 bar, 300 K) -> A (0.1 m^2) -> J (k_in 0.5) -> B (0.06 m^2, k_out 1.0,
/// 1.0 bar), C (0.05 m^2, k_out 2.0, 1.01 bar).
inline ClosedForm tee() {
  const real pR = 1.05e5, H = cp * 300;
  ClosedForm cf;
  cf.H = H;
  auto solve_for = [&](real ua, bool fill) {
    const auto a = from_reservoir(pR, H, ua);
    const real pJ = p0_of(a, H) - 0.5 * a.rho * ua * ua * 0.5;  // inflow port loss k_in = 0.5
    const auto b = branch_to_outlet(pJ, H, 1.0, 1.0e5);
    const auto c = branch_to_outlet(pJ, H, 2.0, 1.01e5);
    if (fill) cf = {{{"A", a}, {"B", b}, {"C", c}}, {{"J", pJ}}, H};
    return 0.1 * a.rho * a.u - 0.06 * b.rho * b.u - 0.05 * c.rho * c.u;
  };
  const real ua = bisect([&](real u) { return solve_for(u, false); }, 1.0, 150.0);
  solve_for(ua, true);
  return cf;
}

/// Manifold: R (1.05 bar, 300 K) -> A (0.12) -> J1 (k_in 0.3) -> {B1 (0.04, k_out 1.2, 1.0 bar),
/// H (0.09, k_out 0.2) -> J2 (k_in 0.4) -> {B2 (0.04, k_out 1.5, 1.0 bar), B3 (0.05, k_out 0.8,
/// 1.005 bar)}}.
inline ClosedForm manifold() {
  const real pR = 1.05e5, H = cp * 300;
  ClosedForm cf;
  auto solve_for = [&](real ua, bool fill) {
    const auto a = from_reservoir(pR, H, ua);
    const real pJ1 = p0_of(a, H) - 0.3 * 0.5 * a.rho * ua * ua;
    const auto b1 = branch_to_outlet(pJ1, H, 1.2, 1.0e5);
    const real mh = 0.12 * a.rho * a.u - 0.04 * b1.rho * b1.u;
    if (mh <= 0) return -1.0;
    const auto h = branch_with_mass(pJ1, H, 0.2, 0.09, mh);
    const real pJ2 = p0_of(h, H) - 0.4 * 0.5 * h.rho * h.u * h.u;
    const auto b2 = branch_to_outlet(pJ2, H, 1.5, 1.0e5);
    const auto b3 = branch_to_outlet(pJ2, H, 0.8, 1.005e5);
    if (fill) cf = {{{"A", a}, {"B1", b1}, {"H", h}, {"B2", b2}, {"B3", b3}}, {{"J1", pJ1}, {"J2", pJ2}}, H};
    return mh - 0.04 * b2.rho * b2.u - 0.05 * b3.rho * b3.u;
  };
  const real ua = bisect([&](real u) { return solve_for(u, false); }, 1.0, 150.0);
  solve_for(ua, true);
  return cf;
}

}  // namespace stdg::tee_closed_form
