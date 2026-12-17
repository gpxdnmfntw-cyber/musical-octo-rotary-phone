#pragma once
// Interphase closures: interfacial drag (T9 Def. 5.1, T9-D5), conductances to the interface
// (Def. 5.3, T9-D6) and their mapping to the T2 heat and mass transfer processes
// (Prop. 5.4). Owner: WP-CLOS (issue #92). Theory: T9 §5 (PR #120); docs/closures.md.

#include <cmath>
#include <numbers>

#include "stdg/closures/properties.hpp"
#include "stdg/closures/scalar.hpp"
#include "stdg/core.hpp"

namespace stdg::closures {

/// Standard acceleration of gravity [m/s^2] (the conventional value g_n, 3rd CGPM 1901).
inline constexpr real standard_gravity = 9.80665;

// ---------------------------------------------------------------------------------------
// Drag (T9 Def. 5.1).

/// Drift velocity of the bubbly/churn topology. No default: the case names it.
enum class drift_model {
  unset,           ///< rejected by validate()
  bundle_bestion,  ///< V_gj = 0.188 sqrt(g D_h drho / rho_2): RELAP-7 closure report eq. (77) (read; Bestion 1990 not read)
  pipe_ishii,      ///< V_gj = sqrt(2) (sigma g drho / rho_1^2)^(1/4): Ishii ANL-77-47 (read)
};

[[nodiscard]] inline const char* to_string(drift_model m) noexcept {
  switch (m) {
    case drift_model::bundle_bestion: return "bundle (Bestion, as in INL/EXT-17-41653 eq. (77))";
    case drift_model::pipe_ishii: return "pipe (Ishii, ANL-77-47)";
    default: return "unset";
  }
}

/// Drift velocities [m/s] of the two topologies: V_gj (vapour in liquid, by the named model)
/// and V_dj = sqrt(2) (sigma g drho / rho_2^2)^(1/4) (liquid in vapour, Ishii's churn form
/// with the gas continuous; its use as the annular-end resistance is T9's modelling choice).
template <class S>
struct drift_velocities {
  S Vgj{0.0}, Vdj{0.0};
};

template <class S>
[[nodiscard]] drift_velocities<S> drift(drift_model model, const S& rho1, const S& rho2, const S& sigma, real Dh,
                                        real g = standard_gravity) {
  const S drho = rho1 - rho2;
  drift_velocities<S> v;
  if (model == drift_model::bundle_bestion) {
    v.Vgj = s_sqrt(drho * (g * Dh) / rho2) * 0.188;
  } else {
    expects(model == drift_model::pipe_ishii, "closures::drift: drift model not named");
    v.Vgj = s_pow(sigma * g * drho / (rho1 * rho1), 0.25) * std::numbers::sqrt2;
  }
  v.Vdj = s_pow(sigma * g * drho / (rho2 * rho2), 0.25) * std::numbers::sqrt2;
  return v;
}

/// C_i = alpha_1 alpha_2 g drho [alpha_1^2 / V_gj^2 + alpha_2^2 / V_dj^2] [kg/m^4];
/// force on the liquid F = C_i |u_r| u_r, u_r = u_2 - u_1 (on the vapour -F).
template <class S>
[[nodiscard]] S drag_coefficient(const S& alpha1, const S& alpha2, const S& rho1, const S& rho2,
                                 const drift_velocities<S>& v, real g = standard_gravity) {
  return alpha1 * alpha2 * (rho1 - rho2) * g *
         (alpha1 * alpha1 / (v.Vgj * v.Vgj) + alpha2 * alpha2 / (v.Vdj * v.Vdj));
}

// ---------------------------------------------------------------------------------------
// Conductances to the interface (T9 Def. 5.3) and the T2 mapping (Prop. 5.4).

/// Exterior Nusselt function of a particle. Named input: the formula is a D30 item.
enum class interphase_nusselt {
  unset,                     ///< rejected by validate()
  ranz_marshall_power_mean,  ///< Nu = (16 + (0.36 Pr^(2/3) Re)^2)^(1/4): power-4 mean of the limits 2 and
                             ///< 0.6 Re^1/2 Pr^1/3, read as printed in INL/EXT-17-41653 eqs. (141), (144)
                             ///< (T9 §7.5, ADR 0074 §1); Ranz-Marshall's original not read
};

[[nodiscard]] inline const char* to_string(interphase_nusselt m) noexcept {
  if (m != interphase_nusselt::ranz_marshall_power_mean) return "unset";
  return "power-4 mean of 2 and 0.6 Re^1/2 Pr^1/3 (as printed in INL/EXT-17-41653 eqs. (141), (144))";
}

/// Nusselt number inside a sphere in the conduction limit, 2 pi^2 / 3 (based on the diameter;
/// derived in docs/closures.md from the first eigenmode of the conducting sphere).
inline constexpr real nu_interior = 2.0 * std::numbers::pi * std::numbers::pi / 3.0;

/// Exterior Nusselt number as a function of Re^2 (analytic in the slip velocity).
template <class S>
[[nodiscard]] S nusselt_exterior(interphase_nusselt model, const S& Re2, const S& Pr) {
  expects(model == interphase_nusselt::ranz_marshall_power_mean, "closures::nusselt_exterior: model not named");
  const S a = s_pow(Pr, 2.0 / 3.0) * 0.36;
  return s_pow(S(16.0) + a * a * Re2, 0.25);
}

/// Liquid- and vapour-side conductances H_1, H_2 [W/(m^3 K)]:
///   d = c_d l_La, l_La = sqrt(sigma / (g drho)), a_i = 6 alpha_1 alpha_2 / d,
///   H_k = a_i Nu_k lambda_k / d, Nu_k = alpha_k Nu_ext(Re_k, Pr_k) + (1 - alpha_k) Nu_int,
///   Re_k = rho_k |u_r| d / mu_k.
template <class S>
struct conductances {
  S H1{0.0}, H2{0.0}, d{0.0};
};

template <class S>
[[nodiscard]] conductances<S> interphase_conductances(interphase_nusselt model, const phase_point<S>& l,
                                                      const phase_point<S>& v, const S& sigma, real c_d,
                                                      real g = standard_gravity) {
  conductances<S> c;
  c.d = s_sqrt(sigma / ((l.rho - v.rho) * g)) * c_d;
  const S ai = l.alpha * v.alpha * 6.0 / c.d;
  const S ur = v.u - l.u;
  auto H = [&](const phase_point<S>& k, const S& alpha_other) {
    const S Re = k.rho * ur * c.d / k.mu;
    const S Nu = k.alpha * nusselt_exterior(model, Re * Re, k.mu * k.cp / k.lambda) + alpha_other * nu_interior;
    return ai * Nu * k.lambda / c.d;
  };
  c.H1 = H(l, v.alpha);
  c.H2 = H(v, l.alpha);
  return c;
}

/// T2 rate coefficients of Prop. 5.4: K^T = H_1 H_2/(H_1 + H_2), nu = (H_1 + H_2) T_s^2/h_fg^2,
/// omega = H_2/(H_1 + H_2), and the interface enthalpy e^I = omega h_1s + (1 - omega) h_2s.
template <class S>
struct t2_rates {
  S KT{0.0}, nu{0.0}, omega{0.0}, eI{0.0};
};

template <class S>
[[nodiscard]] t2_rates<S> rates_from_conductances(const conductances<S>& c, const saturation_point<S>& sat) {
  t2_rates<S> r;
  const S Hs = c.H1 + c.H2;
  const S hfg = sat.hfg();
  r.KT = c.H1 * c.H2 / Hs;
  r.nu = Hs * sat.T * sat.T / (hfg * hfg);
  r.omega = c.H2 / Hs;
  r.eI = r.omega * sat.h1 + (S(1.0) - r.omega) * sat.h2;
  return r;
}

/// Interface velocity U = (T_2 u_1 + T_1 u_2)/(T_1 + T_2) (T2 §4.1, temperature-weighted).
template <class S>
[[nodiscard]] S interface_velocity(const phase_point<S>& l, const phase_point<S>& v) {
  return (v.T * l.u + l.T * v.u) / (l.T + v.T);
}

/// Affinity X^G of the G process (mass into the liquid), T2 eq. (4.4) for two phases (no
/// mixing term): X^G = (e^I + (U - u_1)^2/2 - g_1)/T_1 - (e^I + (U - u_2)^2/2 - g_2)/T_2.
template <class S>
[[nodiscard]] S mass_transfer_affinity(const phase_point<S>& l, const phase_point<S>& v, const S& eI) {
  const S U = interface_velocity(l, v);
  const S d1 = U - l.u, d2 = U - v.u;
  return (eI + d1 * d1 * 0.5 - l.g()) / l.T - (eI + d2 * d2 * 0.5 - v.g()) / v.T;
}

}  // namespace stdg::closures
