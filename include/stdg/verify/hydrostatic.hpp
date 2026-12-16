#pragma once
// Hydrostatic rest states of a gas in an inclined, variable-area pipe (WP L1-V).
//
// With u = 0 the quasi-1D momentum balance d_s(A p) - p A' = A rho g_t reduces to
//   dp/ds = rho g_t(s),  g_t = g . t(s) = -dPhi/ds,
// independent of A(s): the area source p A' and the pressure flux balance exactly. A
// well-balanced scheme must preserve any such (rho(s), p(s)) to round-off. Phi is the
// gravitational potential along the centerline (Phi = g z(s) for elevation z(s)); the
// energy equation is satisfied trivially at rest.
//
// Two closed forms:
//  * isothermal ideal gas:  p = p_ref exp(-(Phi - Phi_ref)/(R T)), rho = p/(R T);
//  * isentropic stiffened gas (polytropic atmosphere): h + Phi = const with dh = dp/rho gives
//      c^2(Phi) = c_ref^2 - (g-1)(Phi - Phi_ref),  P = P_ref (c^2/c_ref^2)^{g/(g-1)},
//      rho = rho_ref (P/P_ref)^{1/g}   (P = p + p_inf).

#include <cmath>

#include "stdg/core.hpp"
#include "stdg/verify/eos.hpp"

namespace stdg::verify {

struct IsothermalAtmosphere {
  real R = 287.0, T = 300.0, p_ref = 1e5, Phi_ref = 0;
  [[nodiscard]] Primitive state(real Phi) const noexcept {
    const real p = p_ref * std::exp(-(Phi - Phi_ref) / (R * T));
    return {p / (R * T), 0, p};
  }
};

struct IsentropicAtmosphere {
  StiffenedGas eos = StiffenedGas::ideal(1.4);
  real rho_ref = 1.2, p_ref = 1e5, Phi_ref = 0;
  [[nodiscard]] Primitive state(real Phi) const {
    const real g = eos.gamma;
    const real c2ref = g * (p_ref + eos.pinf) / rho_ref;
    const real c2 = c2ref - (g - 1) * (Phi - Phi_ref);
    expects(c2 > 0, "IsentropicAtmosphere: potential beyond the vacuum height");
    const real P = (p_ref + eos.pinf) * std::pow(c2 / c2ref, g / (g - 1));
    return {rho_ref * std::pow(P / (p_ref + eos.pinf), 1 / g), 0, P - eos.pinf};
  }
};

}  // namespace stdg::verify
