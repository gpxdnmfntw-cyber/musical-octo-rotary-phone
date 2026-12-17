#pragma once
// The two-phase closure set of T9 at one collocation node: wall heat in the three channels,
// the wall evaporation process W, wall friction, interfacial drag, and interphase heat and
// mass transfer, as sources per unit volume of the BN rows, with admissibility per D19.
// Owner: WP-CLOS (issue #92). Theory: T9 (PR #120); docs/closures.md.
//
// Rows per phase k (0 liquid, 1 vapour), per unit volume (the BN slab multiplies by A):
//   mass      Gamma terms
//   momentum  tau^w_k + drag + momentum of the exchanged mass
//   energy    wall heat a_w q''_k + W + Q + work of the drag + energy of the exchanged mass
// Wall evaporation W (T9 Def. 2.3): Gamma_w = a_w q''_e / (h_2s - h_1); liquid -Gamma_w,
// -Gamma_w u_1, -Gamma_w (h_1 + u_1^2/2); vapour +Gamma_w, +Gamma_w u_1,
// +Gamma_w (h_2s + u_1^2/2). The mixture gains exactly a_w (q''_1 + q''_2 + q''_e).
// Drag (process U_12 of T2 with K^U = C_i |u_r|): f = C_i |u_r| u_r on the liquid momentum,
// V f on its energy, V = (T_2 u_1 + T_1 u_2)/(T_1 + T_2); the vapour gets the opposite.
// Heat (T_12): Q = K^T (T_2 - T_1) to the liquid energy. Mass (G_12): Gamma = nu X^G into the
// liquid, with momentum U Gamma and energy (e^I + U^2/2) Gamma (T9 Prop. 5.4).
// Entropy production of the interphase processes and of friction is returned; it is a sum of
// rate x affinity terms and non-negative for every admissible input (T2 Prop. 4.3,
// T9 Prop. 4.2, 5.2, 5.4). The wall terms' production needs the wall entropy flux and is
// T9 Prop. 2.4 / 3.4 (tested in t9_entropy.py, not recomputed here).

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "stdg/closures/interphase.hpp"
#include "stdg/closures/properties.hpp"
#include "stdg/closures/scalar.hpp"
#include "stdg/closures/wall.hpp"
#include "stdg/core.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/friction.hpp"
#include "stdg/heat/closure.hpp"

namespace stdg::closures {

/// Geometry at a node: hydraulic diameter D_h [m] and heated wall area per unit fluid volume
/// a_w = P_h / A [1/m] (0 for an unheated channel). T9 uses D_h for the Reynolds numbers and
/// the film scale alpha_dry = 4 delta_c / D_h.
struct channel {
  real hydraulic_diameter = 0;
  real heated_area_density = 0;
};

/// Declared inputs of the closure set (T9 §9 item 4: every run-time choice is recorded in the
/// output, report()). Enumerated choices have no default (D32 style); constants carry the T9
/// value and are reported.
struct closure_options {
  boiling_law law = boiling_law::unset;
  heat::NusseltOptions nusselt{};                     ///< single-phase h_c,1 and h_c,2 (T9-D2)
  onset_model onset = onset_model::unset;             ///< delta of psi_delta (T9-D4)
  interphase_nusselt interphase = interphase_nusselt::unset;  ///< Nu_ext (T9-D6)
  drift_model drift = drift_model::unset;             ///< V_gj (T9-D5)
  real phi = 1.0;                                     ///< wall friction multiplier, D36: 1 at M2 (U33: 1 to 2)
  euler::friction_options friction{};                 ///< D33: churchill_colebrook
  real roughness = 0.0;                               ///< relative roughness eps/D_h
  real film_thickness = 25.0e-6;                      ///< delta_c [m] (T9 Def. 3.1; NUREG/IA-0522 §5)
  real c_d = 2.0;                                     ///< interfacial length in Laplace lengths (T9-D6)
  real gravity = standard_gravity;
  real alpha_min = std::cbrt(std::numeric_limits<real>::epsilon());  ///< D19, reported
  /// Prandtl range of the monotonicity check of the Nusselt function (heat::check_nusselt).
  /// Liquid water 275-620 K: 0.81-12.6 (#118); saturated steam 1-15 MPa: 1.17-3.03, and
  /// 50 K superheated 1.01-1.37 (IF97 + IAPWS transport; docs/closures.md). The #118 default
  /// covers both phases.
  real prandtl_min = 0.7, prandtl_max = 14.0;

  /// Throws contract_violation if a choice is not named or a constant is out of range.
  void validate() const {
    expects(law != boiling_law::unset, "closures: the boiling law must be named (T9 §9 item 4)");
    heat::validate(nusselt);
    expects(onset == onset_model::davis_anderson, "closures: the onset model must be named");
    expects(interphase == interphase_nusselt::ranz_marshall_power_mean, "closures: the interphase Nusselt model must be named");
    expects(drift != drift_model::unset, "closures: the drift model must be named (bundle or pipe)");
    expects(std::isfinite(phi) && phi >= 0, "closures: Phi >= 0 (T9 Prop. 4.2)");
    expects(roughness >= 0 && roughness < euler::colebrook_c, "closures: 0 <= roughness < 3.71");
    expects(film_thickness > 0 && c_d > 0 && gravity > 0 && alpha_min > 0, "closures: positive constants");
  }

  [[nodiscard]] std::string report() const {
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "closures: boiling law %s; single-phase Nu %s (n = %.3g, Nu_lam = %.6g, Re %.6g-%.6g); onset %s; "
                  "interphase Nu_ext %s, c_d = %.6g; drift %s; Phi = %.6g; friction %s, eps/D = %.6g; "
                  "delta_c = %.6g m; g = %.8g m/s^2; alpha_min = %.6g",
                  to_string(law), heat::to_string(nusselt.correlation), nusselt.prandtl_exponent, nusselt.nu_laminar,
                  nusselt.re_laminar, nusselt.re_turbulent, to_string(onset), to_string(interphase), c_d,
                  to_string(drift), phi,
                  friction.correlation == euler::friction_correlation::churchill_colebrook ? "churchill_colebrook"
                                                                                           : "churchill_1977",
                  roughness, film_thickness, gravity, alpha_min);
    return buf;
  }
};

/// D30 status of a correlation, constant or material value used by the closures.
struct d30_item {
  const char* item;
  const char* source;
  bool read;
  bool on_m2_path;  ///< baseline of the M2 gate (D30: an unread item blocks the gate)
};

/// Every source-dependent item of the closure set and its D30 status (docs/closures.md).
[[nodiscard]] inline std::vector<d30_item> d30_items() {
  return {
      {"Gorenflo boiling law (T9-D3)", "NUREG/IA-0522 eqs. (3.18)-(3.23), as printed (D36)", true, true},
      {"Thom boiling law", "SI form from secondary sources", false, false},
      {"Jens-Lottes boiling law", "ANL-4627 (JL51)", true, false},
      {"Davis-Anderson onset superheat delta (T9-D4)", "AIChE J. 12 (1966) 774; no secondary read", false, true},
      {"Ranz-Marshall exterior Nusselt Nu_ext (T9-D6)", "original not located; no secondary read", false, true},
      {"Nu_int = 2 pi^2/3", "derived (docs/closures.md, conduction in a sphere)", true, true},
      {"film thickness delta_c = 25 um (T9 Def. 3.1)", "NUREG/IA-0522 §5 (TRACE annular-film breakdown)", true, true},
      {"Bestion drift velocity 0.188 (T9-D5)", "INL/EXT-17-41653 eq. (77) (secondary; Bestion 1990 not read)", true, true},
      {"Ishii drift velocities sqrt(2)(sigma g drho/rho^2)^1/4", "ANL-77-47", true, true},
      {"surface tension of water", "IAPWS R1-76(2014)", true, true},
      {"friction factor churchill_colebrook (T9-D7)", "D33: Benavides-Munoz, Water 16 (2024) 2328 (read)", true, true},
      {"interfacial length scale c_d = 2", "chosen constant of T9-D6 (reported, D16)", true, true},
  };
}

/// Admissibility of the closure evaluation (D19): `invalid` iff an exact condition fails;
/// `extended` (admissible, counted and reported) iff the active boiling law is evaluated
/// outside the data range printed by its source. The remaining flags are reported only.
struct closure_status {
  euler::eos_status status = euler::eos_status::in_table;
  const char* reason = "";                       ///< first failed exact condition (invalid)
  bool boiling_law_outside_data = false;         ///< extended: Jens-Lottes outside 85-2500 psia
  bool pressure_outside_checked_range = false;   ///< p_2 outside 1-15 MPa (range of the T9 checks)
  bool wall_below_saturation_with_vapour = false;  ///< T_w < T_s, alpha_2 > alpha_min (T9 §10 item 7)
  int phases_below_alpha_min = 0;
};

/// Exact admissibility conditions on the real parts of the inputs.
template <class S>
[[nodiscard]] closure_status admissibility(const phase_point<S>& l, const phase_point<S>& v,
                                           const saturation_point<S>& sat, const S& Tw, const closure_options& o) {
  closure_status st;
  auto fail = [&](const char* why) {
    if (st.status != euler::eos_status::invalid) st.reason = why;
    st.status = euler::eos_status::invalid;
  };
  for (const phase_point<S>* ph : {&l, &v}) {
    const real x[] = {value(ph->alpha), value(ph->rho), value(ph->u), value(ph->p), value(ph->T),
                      value(ph->h), value(ph->s), value(ph->mu), value(ph->lambda), value(ph->cp)};
    for (real xi : x)
      if (!std::isfinite(xi)) fail("non-finite phase input");
    if (!(value(ph->alpha) > 0)) fail("alpha_k <= 0");
    if (!(value(ph->rho) > 0)) fail("rho_k <= 0");
    if (!(value(ph->T) > 0)) fail("T_k <= 0");
    if (!(value(ph->mu) > 0) || !(value(ph->lambda) > 0) || !(value(ph->cp) > 0)) fail("transport or c_p <= 0");
    if (value(ph->alpha) < o.alpha_min) ++st.phases_below_alpha_min;
  }
  if (!finite(sat.T) || !finite(sat.h1) || !finite(sat.h2) || !finite(sat.sigma) || !finite(Tw))
    fail("non-finite saturation input or T_w");
  if (!(value(Tw) > 0)) fail("T_w <= 0");
  if (!(value(sat.T) > 0) || !(value(sat.sigma) > 0)) fail("T_s <= 0 or sigma <= 0");
  if (!(value(l.rho) > value(v.rho))) fail("rho_1 <= rho_2");
  if (!(value(sat.hfg()) > 0)) fail("h_fg <= 0");
  if (!(value(sat.h2) - value(l.h) > 0)) fail("h_2s - h_1 <= 0 (T9 Def. 2.3, Prop. 2.4)");
  const real p2 = value(v.p);
  if (o.law == boiling_law::gorenflo && !(p2 > 0 && p2 < p_critical)) fail("Gorenflo needs 0 < p_2 < p_c");
  if (st.status == euler::eos_status::invalid) return st;
  const bool boiling = value(Tw) > value(sat.T);
  if (o.law == boiling_law::jens_lottes && boiling &&
      !(p2 >= boiling_constants::jl_p_lo && p2 <= boiling_constants::jl_p_hi)) {
    st.boiling_law_outside_data = true;
    st.status = euler::eos_status::extended;
  }
  st.pressure_outside_checked_range = !(p2 >= 1.0e6 && p2 <= 15.0e6);
  st.wall_below_saturation_with_vapour = value(Tw) < value(sat.T) && value(v.alpha) > o.alpha_min;
  return st;
}

/// Sources of one phase per unit volume.
template <class S>
struct phase_rows {
  S mass{0.0}, momentum{0.0}, energy{0.0};
};

/// Everything the closure set returns at a node.
template <class S>
struct closure_result {
  std::array<phase_rows<S>, 2> rows{};  ///< 0 liquid, 1 vapour
  wall_heat_t<S> wall;                   ///< flux densities [W/m^2], T_w derivatives included
  S gamma_wall{0.0};                     ///< wall evaporation rate Gamma_w [kg/(m^3 s)]
  S gamma_interphase{0.0};               ///< Gamma_12, mass into the liquid [kg/(m^3 s)]
  S tau_wall[2] = {S(0.0), S(0.0)};      ///< tau^w_k [N/m^3]
  S drag_coeff{0.0};                     ///< C_i [kg/m^4]
  S drag_force{0.0};                     ///< f on the liquid [N/m^3]
  S heat_interphase{0.0};                ///< Q to the liquid [W/m^3]
  conductances<S> H;
  t2_rates<S> rates;
  S production{0.0};                     ///< entropy production of friction and interphase processes [W/(m^3 K)]
  closure_status status;
};

/// The closure set of T9 at one node, for the phase points l (liquid), v (vapour), the
/// saturation point sat, and the wall surface temperature Tw. Throws contract_violation if
/// the options are not valid (validate). For an invalid status the numerical results are
/// not computed (status.status == invalid; D19: no values are returned for an inadmissible
/// state). The caller multiplies the rows by the flow area.
template <class S>
[[nodiscard]] closure_result<S> evaluate(const phase_point<S>& l, const phase_point<S>& v,
                                         const saturation_point<S>& sat, const S& Tw, const channel& ch,
                                         const closure_options& o) {
  o.validate();
  expects(ch.hydraulic_diameter > 0 && ch.heated_area_density >= 0, "closures: D_h > 0, a_w >= 0");
  closure_result<S> r;
  r.status = admissibility(l, v, sat, Tw, o);
  if (r.status.status == euler::eos_status::invalid) return r;
  const real Dh = ch.hydraulic_diameter, aw = ch.heated_area_density;

  // ---- wall heat (T9 §3) and wall evaporation (Def. 2.3)
  wall_heat_t<S>& w = r.wall;
  const wall_weights_t<S> ww = wall_weights(l.alpha, v.alpha, 4.0 * o.film_thickness / Dh);
  w.w1 = ww.w1;
  w.w2 = ww.w2;
  w.hc1 = convective_htc(l, Dh, o.nusselt);
  w.hc2 = convective_htc(v, Dh, o.nusselt);
  w.delta = onset_superheat(o.onset, sat.sigma, sat.T, w.hc1, l.lambda, sat.hfg(), v.rho);
  const boiling_coefficients<S> nb = nucleate_coefficients(o.law, v.p);
  w.flux = wall_heat_partition(Tw, l.T, v.T, sat.T, w.hc1, w.hc2, ww, nb, w.delta, &w.psi, &w.q_nb);
  r.gamma_wall = w.flux.to_evaporation * aw / (sat.h2 - l.h);
  const S ke1 = l.u * l.u * 0.5;
  r.rows[0].mass = S(0.0) - r.gamma_wall;
  r.rows[1].mass = r.gamma_wall;
  r.rows[0].momentum = S(0.0) - r.gamma_wall * l.u;
  r.rows[1].momentum = r.gamma_wall * l.u;
  r.rows[0].energy = w.flux.to_liquid * aw - r.gamma_wall * (l.h + ke1);
  r.rows[1].energy = w.flux.to_vapour * aw + r.gamma_wall * (sat.h2 + ke1);

  // ---- wall friction (T9 §4)
  const S Phi(o.phi);
  r.tau_wall[0] = wall_friction(l, Dh, Phi, o.roughness, o.friction);
  r.tau_wall[1] = wall_friction(v, Dh, Phi, o.roughness, o.friction);
  r.rows[0].momentum = r.rows[0].momentum + r.tau_wall[0];
  r.rows[1].momentum = r.rows[1].momentum + r.tau_wall[1];
  S prod = S(0.0) - r.tau_wall[0] * l.u / l.T - r.tau_wall[1] * v.u / v.T;

  // ---- drag (T9 §5.1), process U_12
  const drift_velocities<S> dv = drift(o.drift, l.rho, v.rho, sat.sigma, Dh, o.gravity);
  r.drag_coeff = drag_coefficient(l.alpha, v.alpha, l.rho, v.rho, dv, o.gravity);
  const S ur = v.u - l.u;
  r.drag_force = r.drag_coeff * s_abs(ur) * ur;
  const S Tsum = l.T + v.T;
  const S V = (v.T * l.u + l.T * v.u) / Tsum;
  r.rows[0].momentum = r.rows[0].momentum + r.drag_force;
  r.rows[1].momentum = r.rows[1].momentum - r.drag_force;
  r.rows[0].energy = r.rows[0].energy + V * r.drag_force;
  r.rows[1].energy = r.rows[1].energy - V * r.drag_force;
  prod = prod + r.drag_force * ((V - l.u) / l.T - (V - v.u) / v.T);

  // ---- heat and mass transfer (T9 §5.2), processes T_12, G_12
  r.H = interphase_conductances(o.interphase, l, v, sat.sigma, o.c_d, o.gravity);
  r.rates = rates_from_conductances(r.H, sat);
  r.heat_interphase = r.rates.KT * (v.T - l.T);
  r.rows[0].energy = r.rows[0].energy + r.heat_interphase;
  r.rows[1].energy = r.rows[1].energy - r.heat_interphase;
  prod = prod + r.heat_interphase * (S(1.0) / l.T - S(1.0) / v.T);
  const S X = mass_transfer_affinity(l, v, r.rates.eI);
  r.gamma_interphase = r.rates.nu * X;
  const S U = interface_velocity(l, v);
  r.rows[0].mass = r.rows[0].mass + r.gamma_interphase;
  r.rows[1].mass = r.rows[1].mass - r.gamma_interphase;
  r.rows[0].momentum = r.rows[0].momentum + U * r.gamma_interphase;
  r.rows[1].momentum = r.rows[1].momentum - U * r.gamma_interphase;
  const S eG = (r.rates.eI + U * U * 0.5) * r.gamma_interphase;
  r.rows[0].energy = r.rows[0].energy + eG;
  r.rows[1].energy = r.rows[1].energy - eG;
  prod = prod + r.gamma_interphase * X;
  r.production = prod;
  return r;
}

}  // namespace stdg::closures
