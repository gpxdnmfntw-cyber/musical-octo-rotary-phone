#pragma once
// Method of manufactured solutions for quasi-1D Euler on a curved variable-area pipe
// (WP L1-V). The fields and the source terms are generated symbolically by
// tools/verification/mms_gen.py into mms_generated.hpp (pure functions); this header adds
// named parameter sets, conserved variables and the Chebyshev-native projection of the
// sources as the solver performs it: sampling at padded CGL nodes followed by DCT-I and the
// unweighted L2 projection Pi_N (stdg::cheb::typed, PLAN.md D3/D15).
//
// The sources are the residual of the manufactured fields; the discrete equations to be
// verified read  d_t(A rho) + d_s(A rho u) = S_m  etc. (see mms_generated.hpp), i.e. the
// source is added to the RIGHT-hand side. Curvature of the centerline enters only through
// the gravity projection g_t(s) = g . t(s) = -g sin(theta(s)).

#include <array>
#include <cmath>
#include <cstddef>

#include "stdg/cheb/typed.hpp"
#include "stdg/verify/eos.hpp"
#include "stdg/verify/mms_generated.hpp"

namespace stdg::verify::mms {

using gen::EosParams;
using gen::Params;

/// A manufactured-solution case: field parameters plus the EOS.
struct Case {
  Params P;
  StiffenedGas eos;
  [[nodiscard]] EosParams eos_params() const noexcept { return {eos.gamma, eos.pinf, eos.q}; }
  /// Domain [0, L].
  [[nodiscard]] real length() const noexcept { return P.L; }
};

/// Ideal gas (air-like) over a curved, inclined pipe with gravity; moderate Mach number.
[[nodiscard]] inline Case ideal_gas_case() noexcept {
  return {{2.0, 1.0, 0.3, 0.2, 0.4, 9.81, 1.2, 0.10, 30.0, 20.0, 0.2, 40.0, 1e5, 0.05, 50.0},
          StiffenedGas::ideal(1.4)};
}
/// Same without gravity.
[[nodiscard]] inline Case ideal_gas_no_gravity_case() noexcept {
  Case c = ideal_gas_case();
  c.P.g = 0;
  return c;
}
/// Stiffened-gas water (gamma = 4.4, p_inf = 6e8 Pa, the customary water parameters).
[[nodiscard]] inline Case stiffened_water_case() noexcept {
  return {{2.0, 1.0, 0.3, 0.2, 0.4, 9.81, 1000.0, 0.01, 30.0, 5.0, 0.2, 40.0, 1e7, 0.05, 50.0},
          StiffenedGas{4.4, 6e8, 0}};
}
/// Low-Mach ideal-gas case: u0 = M c0, pressure and density fluctuations O(M^2), time scale
/// the advective one (2 pi u0/L).
[[nodiscard]] inline Case low_mach_case(real mach) noexcept {
  Case c{{2.0, 1.0, 0.3, 0.2, 0.4, 9.81, 1.2, 0, 0, 0, 0.2, 0, 1e5, 0, 0}, StiffenedGas::ideal(1.4)};
  const real c0 = std::sqrt(c.eos.gamma * c.P.p0 / c.P.rho0);
  c.P.u0 = mach * c0;
  c.P.ap = mach * mach;
  c.P.ar = mach * mach / c.eos.gamma;
  const real w = 2 * 3.141592653589793 * c.P.u0 / c.P.L;
  c.P.wr = w;
  c.P.wu = 1.3 * w;
  c.P.wp = 0.7 * w;
  return c;
}

[[nodiscard]] inline real area(const Case& c, real s) noexcept { return gen::area(c.P, s); }
[[nodiscard]] inline real darea(const Case& c, real s) noexcept { return gen::darea(c.P, s); }
/// g_t(s) = g . t(s).
[[nodiscard]] inline real gravity_tangent(const Case& c, real s) noexcept {
  return gen::gravity_tangent(c.P, s);
}
[[nodiscard]] inline Primitive primitive(const Case& c, real s, real t) noexcept {
  const auto w = gen::primitive(c.P, s, t);
  return {w.rho, w.u, w.p};
}
/// Conserved variables including the area: (A rho, A rho u, A rho E).
[[nodiscard]] inline std::array<real, 3> conserved(const Case& c, real s, real t) noexcept {
  const Primitive w = primitive(c, s, t);
  const real A = area(c, s);
  return {A * w.rho, A * w.rho * w.u, A * total_energy_density(c.eos, w)};
}
/// Source terms (S_m, S_q, S_E) at (s, t).
[[nodiscard]] inline std::array<real, 3> source(const Case& c, real s, real t) noexcept {
  const auto S = gen::source(c.P, c.eos_params(), s, t);
  return {S.m, S.q, S.e};
}

/// Source projected as the solver does on a space-time element [sa,sb] x [ta,tb]:
/// sampling on the padded tensor CGL grid (M0+1)x(M1+1), DCT-I, then Pi_{N0} x Pi_{N1}.
/// Component order (S_m, S_q, S_E); axis 0 = space, axis 1 = time.
template <std::size_t N0, std::size_t N1, std::size_t M0, std::size_t M1>
[[nodiscard]] std::array<cheb::typed::coeffs2<N0, N1>, 3> project_source(
    const Case& c, real sa, real sb, real ta, real tb) {
  static_assert(M0 >= N0 && M1 >= N1);
  std::array<cheb::typed::coeffs2<N0, N1>, 3> out;
  for (std::size_t k = 0; k < 3; ++k) {
    const auto nodal = cheb::typed::sample<M0, M1>([&](real xi, real tau) {
      return source(c, 0.5 * (sa + sb) + 0.5 * (sb - sa) * xi,
                    0.5 * (ta + tb) + 0.5 * (tb - ta) * tau)[k];
    });
    out[k] = cheb::typed::project<N0, N1>(cheb::typed::from_nodes(nodal));
  }
  return out;
}

/// Spatial-only variant on [sa,sb] at fixed time t (for steady or time-frozen checks).
template <std::size_t N, std::size_t M>
[[nodiscard]] std::array<cheb::typed::coeffs<N>, 3> project_source_space(const Case& c, real sa,
                                                                          real sb, real t) {
  static_assert(M >= N);
  std::array<cheb::typed::coeffs<N>, 3> out;
  for (std::size_t k = 0; k < 3; ++k) {
    const auto nodal = cheb::typed::sample<M>(
        [&](real xi) { return source(c, 0.5 * (sa + sb) + 0.5 * (sb - sa) * xi, t)[k]; });
    out[k] = cheb::typed::project<N>(cheb::typed::from_nodes(nodal));
  }
  return out;
}

}  // namespace stdg::verify::mms
