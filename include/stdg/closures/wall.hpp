#pragma once
// Wall closures of the two-phase model: wall contact weights, nucleate boiling laws, the
// onset scale and saturation cap, the wall heat partition into the three channels of T9-D1,
// and two-phase wall friction. Owner: WP-CLOS (issue #92).
// Theory: T9 §2-§4 (PR #120), decisions T9-D1..D4, T9-D7, D36; docs/closures.md.
//
// All functions are pointwise, templated on the scalar S (real, complex, dual), and exact in
// every input including the wall surface temperature T_w (the trace of the wall solution;
// heat::SurfaceClosure calls it `Ts`, T9 calls the saturation temperature T_s).

#include <cmath>
#include <limits>
#include <numbers>

#include "stdg/closures/properties.hpp"
#include "stdg/closures/scalar.hpp"
#include "stdg/core.hpp"
#include "stdg/euler/friction.hpp"
#include "stdg/heat/closure.hpp"

namespace stdg::closures {

/// Critical pressure of water [Pa] (IAPWS-IF97), the reduction pressure of Gorenflo's F_P.
inline constexpr real p_critical = 22.064e6;

// ---------------------------------------------------------------------------------------
// Nucleate boiling, q''_nb = B(p) (T_w - T_s)_+^m(p) (T9 Def. 3.2, T9-D3).

/// The nucleate boiling law. No default: the case names it (T9 §9 item 4, D36: Gorenflo is
/// the law of the M2 gate; Jens-Lottes is not admissible for it and stays selectable).
enum class boiling_law {
  unset,        ///< rejected by validate()
  gorenflo,     ///< as printed in NUREG/IA-0522 eqs. (3.18)-(3.23) (read; D36)
  thom,         ///< SI form from secondary sources (not read)
  jens_lottes,  ///< ANL-4627 (read), exact SI conversion
};

[[nodiscard]] inline const char* to_string(boiling_law l) noexcept {
  switch (l) {
    case boiling_law::gorenflo: return "Gorenflo (NUREG/IA-0522 (3.18)-(3.23))";
    case boiling_law::thom: return "Thom (SI form, not read)";
    case boiling_law::jens_lottes: return "Jens-Lottes (ANL-4627)";
    default: return "unset";
  }
}

/// Constants of the laws (T9 Def. 3.2; t9_common.py nb_*).
struct boiling_constants {
  // Gorenflo: h = h0 F_P (q/q0)^n, F_P = 1.73 p_r^0.27 + (6.1 + 0.68/(1 - p_r)) p_r^2,
  // n = 0.9 - 0.3 p_r^0.15.
  static constexpr real gorenflo_h0 = 5600.0;   // W/(m^2 K)
  static constexpr real gorenflo_q0 = 20000.0;  // W/m^2
  // Thom: dT = 22.65 (q / MW m^-2)^(1/2) exp(-p / 87 bar).
  static constexpr real thom_c = 22.65;    // K
  static constexpr real thom_p = 87.0e5;   // Pa
  // Jens-Lottes: dT[F] = 60 (q / 1e6 Btu h^-1 ft^-2)^(1/4) exp(-p / 900 psia), exact SI.
  static constexpr real jl_btu_hft2 = 3.15459074506;  // W/m^2 per Btu/(h ft^2)
  static constexpr real jl_psi = 6894.757293168;      // Pa per psi
  static constexpr real jl_c = 60.0 / 1.8;            // K
  static constexpr real jl_p = 900.0 * jl_psi;        // Pa
  // Jens-Lottes data range as printed in ANL-4627 (T9 Def. 3.2): 85-2500 psia.
  static constexpr real jl_p_lo = 85.0 * jl_psi, jl_p_hi = 2500.0 * jl_psi;
};

/// Coefficient and exponent of q'' = B dT^m, as functions of the vapour pressure p.
template <class S>
struct boiling_coefficients {
  S logB{0.0};  ///< ln B (B in W/(m^2 K^m))
  S m{0.0};
  [[nodiscard]] S B() const { return s_exp(logB); }
};

/// (ln B, m) of the law at pressure p (Pa). Gorenflo needs 0 < p < p_c.
template <class S>
[[nodiscard]] boiling_coefficients<S> nucleate_coefficients(boiling_law law, const S& p) {
  using C = boiling_constants;
  boiling_coefficients<S> r;
  switch (law) {
    case boiling_law::gorenflo: {
      const S pr = p / p_critical;
      const S FP = s_pow(pr, 0.27) * 1.73 + (S(6.1) + S(0.68) / (S(1.0) - pr)) * pr * pr;
      const S n = S(0.9) - s_pow(pr, 0.15) * 0.3;
      r.m = S(1.0) / (S(1.0) - n);
      r.logB = r.m * (s_log(FP * C::gorenflo_h0) - n * std::log(C::gorenflo_q0));
      return r;
    }
    case boiling_law::thom:
      r.m = S(2.0);
      r.logB = S(std::log(1.0e6)) + (p / C::thom_p - std::log(C::thom_c)) * 2.0;
      return r;
    case boiling_law::jens_lottes:
      r.m = S(4.0);
      r.logB = S(std::log(1.0e6 * C::jl_btu_hft2)) + (p / C::jl_p - std::log(C::jl_c)) * 4.0;
      return r;
    default:
      expects(false, "closures::nucleate_coefficients: boiling law not named");
      return r;
  }
}

/// q''_nb = B (dT)_+^m [W/m^2], dT = T_w - T_s. C^1 with Lipschitz derivative at dT = 0 for
/// m >= 2 (T9 §3.3: m >= 2.61, 2, 4 over 1-15 MPa); zero with zero derivative for dT <= 0.
template <class S>
[[nodiscard]] S nucleate_flux(const boiling_coefficients<S>& c, const S& dT) {
  if (!(value(dT) > 0)) return S(0.0);
  return s_exp(c.logB + c.m * s_log(dT));
}

// ---------------------------------------------------------------------------------------
// Wall contact weights (T9 Def. 3.1).

/// Wetted fraction w_1 = alpha_1/(alpha_1 + alpha_dry) and vapour weight
/// w_2 = alpha_2 (1 - w_1), alpha_dry = 4 delta_c / D_h.
template <class S>
struct wall_weights_t {
  S w1{0.0}, w2{0.0};
};

template <class S>
[[nodiscard]] wall_weights_t<S> wall_weights(const S& alpha1, const S& alpha2, real alpha_dry) {
  wall_weights_t<S> w;
  w.w1 = alpha1 / (alpha1 + alpha_dry);
  w.w2 = alpha2 * (S(1.0) - w.w1);
  return w;
}

// ---------------------------------------------------------------------------------------
// Onset scale and saturation cap (T9 Def. 3.3, T9-D4).

/// Model of the onset superheat delta of psi_delta. Named input: the formula is a D30 item.
enum class onset_model {
  unset,          ///< rejected by validate()
  davis_anderson  ///< delta = 8 sigma T_s (1 + cos theta) h_c1 / (lambda_1 h_fg rho_2): read as printed in
                  ///< Forrest et al., OSTI 1259849, eq. (17) (T9 §7.5, ADR 0074 §1); Davis-Anderson not read
};

[[nodiscard]] inline const char* to_string(onset_model m) noexcept {
  return m == onset_model::davis_anderson ? "Davis-Anderson (as printed in OSTI 1259849 eq. (17))" : "unset";
}

/// delta [K] of the named onset model, with the contact angle theta [degrees] a named input
/// (ADR 0074 §1: no library default; the M2 configuration sets 90 degrees, where 1 + cos theta
/// rounds to 1 and delta is T9's form 8 sigma T_s h_c1 / (lambda_1 h_fg rho_2)). Options are
/// validated before (0 <= theta < 180 degrees, so 1 + cos theta > 0 and delta > 0).
template <class S>
[[nodiscard]] S onset_superheat(onset_model model, real contact_angle_deg, const S& sigma, const S& Ts, const S& hc1,
                                const S& lambda1, const S& hfg, const S& rho2) {
  expects(model == onset_model::davis_anderson, "closures::onset_superheat: onset model not named");
  const real wet = 1.0 + std::cos(contact_angle_deg * (std::numbers::pi / 180.0));
  return sigma * Ts * hc1 * (8.0 * wet) / (lambda1 * hfg * rho2);
}

/// psi_delta(x) = x_+^2 / (x_+ + delta): C^1, 0 <= psi <= x_+, derivative Lipschitz with
/// constant 2/delta, psi -> x - delta for x >> delta (T9 Def. 3.3).
template <class S>
[[nodiscard]] S soft_plus(const S& x, const S& delta) {
  const S xp = pos(x);
  return xp * xp / (xp + delta);
}

// ---------------------------------------------------------------------------------------
// Single-phase convection evaluated with the phase velocity (T9 §3.2, T9-D2).

/// Phase Reynolds number rho |u| D / mu.
template <class S>
[[nodiscard]] S reynolds(const phase_point<S>& ph, real D) {
  return ph.rho * s_abs(ph.u) * D / ph.mu;
}

/// h_c,k = Nu(Re_k, Pr_k) lambda_k / D_h with the single-phase Nusselt function of WP-HS
/// (heat::nusselt, D32): C^3 in Re on Re >= 0 with dNu/dRe(0) = 0 and Nu(0) = Nu_lam > 0,
/// so h_c,k is C^1 in u_k at u_k = 0 (review of #120, B3(a)).
template <class S>
[[nodiscard]] S convective_htc(const phase_point<S>& ph, real Dh, const heat::NusseltOptions& nu) {
  return heat::nusselt(reynolds(ph, Dh), ph.mu * ph.cp / ph.lambda, nu) * ph.lambda / Dh;
}

// ---------------------------------------------------------------------------------------
// Wall heat partition (T9 Def. 3.3).

/// Wall heat flux densities [W/m^2] in the three channels of T9-D1 (heat::WallFlux):
///   to_liquid      q''_1 = w_1 h_c1 [(T_w - T_1) - psi_delta(T_w - T_s)]
///   to_vapour      q''_2 = w_2 h_c2 (T_w - T_2)
///   to_evaporation q''_e = w_1 [B (T_w - T_s)_+^m + h_c1 psi_delta(T_w - T_s)]
/// with the intermediate quantities. The total to the wetted wall, w_1 [h_c1 (T_w - T_1) +
/// q''_nb], is independent of psi.
template <class S>
struct wall_heat_t {
  heat::WallFlux<S> flux;
  S hc1{0.0}, hc2{0.0}, w1{0.0}, w2{0.0}, delta{0.0}, psi{0.0}, q_nb{0.0};
};

/// The partition for given coefficients (T9 Def. 3.3 / t9_common.wall_heat).
template <class S>
[[nodiscard]] heat::WallFlux<S> wall_heat_partition(const S& Tw, const S& T1, const S& T2, const S& Ts, const S& hc1,
                                                    const S& hc2, const wall_weights_t<S>& w,
                                                    const boiling_coefficients<S>& nb, const S& delta, S* psi_out = nullptr,
                                                    S* qnb_out = nullptr) {
  const S x = Tw - Ts;
  const S psi = soft_plus(x, delta);
  const S qnb = nucleate_flux(nb, x);
  heat::WallFlux<S> f;
  f.to_liquid = w.w1 * hc1 * ((Tw - T1) - psi);
  f.to_vapour = w.w2 * hc2 * (Tw - T2);
  f.to_evaporation = w.w1 * (qnb + hc1 * psi);
  if (psi_out) *psi_out = psi;
  if (qnb_out) *qnb_out = qnb;
  return f;
}

// ---------------------------------------------------------------------------------------
// Two-phase wall friction (T9 Def. 4.1, T9-D7, D33, D36).

/// tau^w_k = -Phi f(Re_k) alpha_k rho_k |u_k| u_k / (2 D_h) [N/m^3], written as
/// -Phi alpha_k mu_k u_k phi(Re_k) / (2 D_h^2) with phi = f Re the WP-FRIC function
/// (euler::friction_phi; default churchill_colebrook, D33), which is analytic at u_k = 0 with
/// slope -32 Phi alpha_k mu_k / D_h^2 (T9 Prop. 4.2(c)). Phi >= 0 is an input (D36: Phi = 1
/// at M2, assumption U33 with range 1 to 2). -u_k tau^w_k >= 0 for each phase (Prop. 4.2(a)).
template <class S>
[[nodiscard]] S wall_friction(const phase_point<S>& ph, real Dh, const S& Phi, real roughness,
                              const euler::friction_options& fo) {
  const S phi = euler::friction_phi(reynolds(ph, Dh), roughness, fo);
  return S(-1.0) * Phi * ph.alpha * ph.mu * ph.u * phi / (2.0 * Dh * Dh);
}

}  // namespace stdg::closures
