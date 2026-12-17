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

/// A Prandtl-number interval [lo, hi] for the monotonicity check of the Nusselt function.
struct prandtl_range {
  real lo = std::numeric_limits<real>::quiet_NaN();
  real hi = std::numeric_limits<real>::quiet_NaN();
};

/// The single-phase correlation of both phase channels on the secondary side of the steam
/// generator (ADR 0073, assumption U31 as extended by D73): Dittus-Boelter with n = 0.4 (the
/// fluid is heated), multiplier 1, Nu_lam = 48/11, bounds 2300 and 1e4; no pitch-to-diameter
/// factor (none read). A named option: closure_options has no default and the case sets it.
/// The sensitivity case is Gnielinski on all surfaces together (U31).
[[nodiscard]] inline heat::NusseltOptions u31_secondary_side_nusselt() {
  heat::NusseltOptions n;
  n.correlation = heat::TurbulentCorrelation::dittus_boelter;
  n.prandtl_exponent = 0.4;
  n.nu_laminar = 48.0 / 11.0;
  n.re_laminar = 2300.0;
  n.re_turbulent = 1.0e4;
  return n;
}

/// Declared inputs of the closure set (T9 §9 item 4: every run-time choice is recorded in the
/// output, report()). Enumerated choices have no default (D32 style); constants carry the T9
/// value and are reported. They are validated once, when a closure_set is constructed
/// (outside a frame); evaluate() does not throw (ADR 0052 §5, ADR 0074 §2).
struct closure_options {
  boiling_law law = boiling_law::unset;
  heat::NusseltOptions nusselt{};                     ///< single-phase h_c,1 and h_c,2 (T9-D2); M2: u31_secondary_side_nusselt()
  onset_model onset = onset_model::unset;             ///< delta of psi_delta (T9-D4)
  /// Contact angle theta [degrees] of the onset model (ADR 0074 §1): a named input with no
  /// default; the M2 configuration sets 90 and the gate report states it as an assumption.
  real contact_angle_deg = std::numeric_limits<real>::quiet_NaN();
  interphase_nusselt interphase = interphase_nusselt::unset;  ///< Nu_ext (T9-D6)
  drift_model drift = drift_model::unset;             ///< V_gj (T9-D5)
  real phi = 1.0;                                     ///< wall friction multiplier, D36: 1 at M2 (U33: 1 to 2)
  euler::friction_options friction{};                 ///< D33: churchill_colebrook
  real roughness = 0.0;                               ///< relative roughness eps/D_h
  real film_thickness = 25.0e-6;                      ///< delta_c [m] (T9 Def. 3.1; NUREG/IA-0522 §5)
  real c_d = 2.0;                                     ///< interfacial length in Laplace lengths (T9-D6)
  real gravity = standard_gravity;
  real alpha_min = std::cbrt(std::numeric_limits<real>::epsilon());  ///< D19, reported
  /// Prandtl ranges of the monotonicity check of the Nusselt function (heat::check_nusselt,
  /// D32 §2), one per phase channel (ADR 0073 §5). Liquid: the default of PR #118 (liquid water
  /// 275-620 K, 0.1-20 MPa: 0.81-12.6, widened). Vapour: no default; computed from IF97 and
  /// stdg::eos::transport (if97_pair.hpp: m2_vapour_prandtl_range(), 1-15 MPa, saturation to
  /// 30 K superheat, T9 §9), not taken from the liquid range.
  prandtl_range liquid_prandtl{0.7, 14.0};
  prandtl_range vapour_prandtl{};

  /// Throws contract_violation if a choice is not named or a constant is out of range.
  void validate() const {
    expects(law != boiling_law::unset, "closures: the boiling law must be named (T9 §9 item 4)");
    heat::validate(nusselt);
    expects(onset == onset_model::davis_anderson, "closures: the onset model must be named");
    expects(std::isfinite(contact_angle_deg) && contact_angle_deg >= 0 && contact_angle_deg < 180,
            "closures: the contact angle of the onset model must be named, 0 <= theta < 180 degrees (ADR 0074)");
    expects(interphase == interphase_nusselt::ranz_marshall_power_mean, "closures: the interphase Nusselt model must be named");
    expects(drift != drift_model::unset, "closures: the drift model must be named (bundle or pipe)");
    expects(std::isfinite(phi) && phi >= 0, "closures: Phi >= 0 (T9 Prop. 4.2)");
    expects(roughness >= 0 && roughness < euler::colebrook_c, "closures: 0 <= roughness < 3.71");
    expects(film_thickness > 0 && c_d > 0 && gravity > 0 && alpha_min > 0 && std::isfinite(film_thickness) &&
                std::isfinite(c_d) && std::isfinite(gravity) && std::isfinite(alpha_min),
            "closures: positive constants");
    for (const prandtl_range* r : {&liquid_prandtl, &vapour_prandtl})
      expects(std::isfinite(r->lo) && std::isfinite(r->hi) && r->lo > 0 && r->hi >= r->lo,
              "closures: the Prandtl range of each phase must be given, 0 < lo <= hi (ADR 0073 §5)");
  }

  [[nodiscard]] std::string report() const {
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "closures: boiling law %s; single-phase Nu %s (n = %.3g, Nu_lam = %.6g, Re %.6g-%.6g); onset %s, "
                  "contact angle %.6g deg; interphase Nu_ext %s, c_d = %.6g; drift %s; Phi = %.6g; friction %s, "
                  "eps/D = %.6g; delta_c = %.6g m; g = %.8g m/s^2; alpha_min = %.6g",
                  to_string(law), heat::to_string(nusselt.correlation), nusselt.prandtl_exponent, nusselt.nu_laminar,
                  nusselt.re_laminar, nusselt.re_turbulent, to_string(onset), contact_angle_deg, to_string(interphase), c_d,
                  to_string(drift), phi,
                  friction.correlation == euler::friction_correlation::churchill_colebrook ? "churchill_colebrook"
                                                                                           : "churchill_1977",
                  roughness, film_thickness, gravity, alpha_min);
    return buf;
  }
};

/// D30 status of a correlation, constant or material value used by the closures, as T9 §7.5
/// lists it (ADR 0074 §1; T9 at PR #120). `read` means checked in a source that was read
/// (primary, or a secondary that prints it, cited "as printed in"); an item that is `not read`
/// and on the path of a gate holds that gate (ADR 0030 §2). Thom is `not read` and on no gate
/// path (ADR 0076 §1): it is printed with the label `not read` and may not be the boiling law
/// of M1 or M2 while so.
struct d30_item {
  const char* item;
  const char* source;
  bool read;
  bool on_m2_path;  ///< on the path of the M2 gate (its verdict, a calibration or an admissibility decision uses it)
  bool on_m1_path = false;  ///< on the path of the M1 gate as well
};

/// Every source-dependent item of the closure set and its D30 status (T9 §7.5; docs/closures.md).
/// The two equations of OSTI 1259849 eq. (17) and INL/EXT-17-41653 eqs. (141), (144) are
/// confirmed by the reviewer of PR #120 (ADR 0074 §1, ADR 0076 §3); an equation that cannot be
/// confirmed returns its item to `not read`.
[[nodiscard]] inline std::vector<d30_item> d30_items() {
  return {
      {"Gorenflo boiling law (T9-D3)", "as printed in NUREG/IA-0522 eqs. (3.18)-(3.23) (D36)", true, true},
      {"single-phase Nu: Dittus-Boelter (n = 0.4 secondary side, U31/D73), Nu_lam = 48/11, bounds 2300 and 1e4",
       "not read; D30 §3 item owned by WP-HS (#118), covers every surface (ADR 0073 §6)", false, true, true},
      {"Thom boiling law", "not read; a comparison labelled `not read`, on no gate path (ADR 0076)", false, false},
      {"Jens-Lottes boiling law", "ANL-4627 (JL51); not admissible for the M2 gate (D36)", true, false},
      {"Davis-Anderson onset superheat delta (T9-D4), contact angle a named input (M2: 90 deg)",
       "as printed in Forrest et al., OSTI 1259849, eq. (17) (T9 §7.5)", true, true},
      {"Nu_ext limits 2 and 0.6 Re^1/2 Pr^1/3, d = 2 l_La (T9-D6)",
       "as printed in INL/EXT-17-41653 eqs. (141), (144) (T9 §7.5); Ranz-Marshall not read", true, true},
      {"power-4 mean of the Nu_ext limits (T9 Def. 5.3)", "construction of T9 (no source item)", true, true},
      {"Nu_int = 2 pi^2/3", "derived (T9 Remark 5.3a; docs/closures.md, conduction in a sphere)", true, true},
      {"film thickness delta_c = 25 um (T9 Def. 3.1)", "NUREG/IA-0522 §5 (TRACE annular-film breakdown); chosen constant", true, true},
      {"Bestion drift velocity 0.188 (T9-D5)", "as printed in INL/EXT-17-41653 eq. (77) (Bestion 1990 not read)", true, true},
      {"Ishii drift velocities sqrt(2)(sigma g drho/rho^2)^1/4", "ANL-77-47", true, true},
      {"surface tension of water", "IAPWS R1-76(2014)", true, true},
      {"friction factor churchill_colebrook (T9-D7)", "D33: Benavides-Munoz, Water 16 (2024) 2328 (read)", true, true},
      {"interfacial length scale c_d = 2", "chosen constant of T9-D6 (reported, D16)", true, true},
  };
}

/// The validated closure set: options checked once, at construction, outside a frame
/// (throws contract_violation on an unnamed choice or a constant out of range, ADR 0074 §2),
/// and the monotonicity check of the Nusselt function over the Prandtl range of each phase
/// channel (D32 §2, ADR 0073 §5), whose result is kept and reported; construction throws if Nu
/// decreases with Re for these options. evaluate() takes a closure_set and does not throw.
class closure_set {
public:
  explicit closure_set(const closure_options& o) : o_(o) {
    o_.validate();
    liquid_check_ = heat::check_nusselt(o_.nusselt, o_.liquid_prandtl.lo, o_.liquid_prandtl.hi);
    vapour_check_ = heat::check_nusselt(o_.nusselt, o_.vapour_prandtl.lo, o_.vapour_prandtl.hi);
    expects(liquid_check_.monotone && vapour_check_.monotone,
            "closures: the Nusselt function decreases with Re over a phase's Prandtl range (D32 §2, ADR 0073 §5)");
  }
  [[nodiscard]] const closure_options& options() const noexcept { return o_; }
  [[nodiscard]] const heat::NusseltCheck& liquid_monotonicity() const noexcept { return liquid_check_; }
  [[nodiscard]] const heat::NusseltCheck& vapour_monotonicity() const noexcept { return vapour_check_; }
  [[nodiscard]] std::string report() const {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "; Nu monotone in Re: liquid Pr %.4g-%.4g (margin %.4g, min slope %.4g), vapour Pr %.4g-%.4g "
                  "(margin %.4g, min slope %.4g)",
                  liquid_check_.pr_lo, liquid_check_.pr_hi, liquid_check_.min_margin, liquid_check_.min_slope,
                  vapour_check_.pr_lo, vapour_check_.pr_hi, vapour_check_.min_margin, vapour_check_.min_slope);
    return o_.report() + buf;
  }

private:
  closure_options o_;
  heat::NusseltCheck liquid_check_{}, vapour_check_{};
};

/// Admissibility of the closure evaluation (ADR 0019 §2, ADR 0074 §2), with the shared status
/// type (euler::eos_status; no new enum):
///   invalid   exactly where an evaluated formula is undefined or an input is not finite (a
///             non-positive argument of a root, power or logarithm, a zero or negative
///             denominator, the pole of the Gorenflo pressure factor at p_c); a condition
///             applies only to the laws that are selected. No values are returned; the
///             residual is then `inadmissible`, a recoverable failure (ADR 0019 §1);
///   extended  a printed data range of the selected law is exceeded: only Jens-Lottes
///             (85-2500 psia, ANL-4627) while boiling. The value is returned. Gorenflo has no
///             printed pressure range in the source that was read (NUREG/IA-0522), and none is
///             invented; Thom is not read; Dittus-Boelter and its bounds are not read (U31);
///   reported  the remaining flags; they never reject.
/// No threshold is chosen anywhere.
struct closure_status {
  euler::eos_status status = euler::eos_status::in_table;
  const char* reason = "";                       ///< first failed exact condition (invalid)
  bool boiling_law_outside_data = false;         ///< extended: Jens-Lottes outside 85-2500 psia
  bool pressure_outside_checked_range = false;   ///< p_2 outside 1-15 MPa (range of the T9 checks)
  bool wall_below_saturation_with_vapour = false;  ///< T_w < T_s, alpha_2 > alpha_min (T9 §10 item 7)
  int phases_below_alpha_min = 0;
};

/// Exact admissibility conditions on the real parts of the inputs. Does not throw.
template <class S>
[[nodiscard]] closure_status admissibility(const phase_point<S>& l, const phase_point<S>& v,
                                           const saturation_point<S>& sat, const S& Tw, const channel& ch,
                                           const closure_options& o) {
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
  const real Dh = ch.hydraulic_diameter, aw = ch.heated_area_density;
  if (!(std::isfinite(Dh) && Dh > 0)) fail("D_h <= 0 or not finite");
  if (!(std::isfinite(aw) && aw >= 0)) fail("a_w < 0 or not finite");
  if (st.status == euler::eos_status::invalid) return st;
  // Reynolds numbers of the wall and interphase closures: finite inputs can still overflow
  for (const phase_point<S>* ph : {&l, &v}) {
    const real re_wall = value(ph->rho) * std::abs(value(ph->u)) * Dh / value(ph->mu);
    const real re_int = value(ph->rho) * std::abs(value(v.u) - value(l.u)) / value(ph->mu);
    if (!std::isfinite(re_wall) || !std::isfinite(re_int)) fail("non-finite Reynolds number (overflow)");
  }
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

/// True iff the real part of every value a closure_result returns is finite.
template <class S>
[[nodiscard]] bool result_finite(const closure_result<S>& r) {
  const wall_heat_t<S>& w = r.wall;
  const S x[] = {r.rows[0].mass, r.rows[0].momentum, r.rows[0].energy, r.rows[1].mass, r.rows[1].momentum,
                 r.rows[1].energy, w.flux.to_liquid, w.flux.to_vapour, w.flux.to_evaporation, w.hc1, w.hc2,
                 w.w1, w.w2, w.delta, w.psi, w.q_nb, r.gamma_wall, r.gamma_interphase, r.tau_wall[0],
                 r.tau_wall[1], r.drag_coeff, r.drag_force, r.heat_interphase, r.H.H1, r.H.H2, r.H.d,
                 r.rates.KT, r.rates.nu, r.rates.omega, r.rates.eI, r.production};
  for (const S& xi : x)
    if (!finite(xi)) return false;
  return true;
}

/// The closure set of T9 at one node, for the phase points l (liquid), v (vapour), the
/// saturation point sat, the wall surface temperature Tw and the channel geometry ch, with the
/// options validated at the construction of cs. Does not throw (ADR 0052 §5, ADR 0074 §2): an
/// inadmissible input gives status.status == invalid and the numerical results are not
/// computed (D19: no values are returned for an inadmissible state). A result with any
/// non-finite value is also invalid ("non-finite result"); its values are not to be used.
/// The caller multiplies the rows by the flow area.
template <class S>
[[nodiscard]] closure_result<S> evaluate(const phase_point<S>& l, const phase_point<S>& v,
                                         const saturation_point<S>& sat, const S& Tw, const channel& ch,
                                         const closure_set& cs) {
  const closure_options& o = cs.options();
  closure_result<S> r;
  r.status = admissibility(l, v, sat, Tw, ch, o);
  if (r.status.status == euler::eos_status::invalid) return r;
  const real Dh = ch.hydraulic_diameter, aw = ch.heated_area_density;

  // ---- wall heat (T9 §3) and wall evaporation (Def. 2.3)
  wall_heat_t<S>& w = r.wall;
  const wall_weights_t<S> ww = wall_weights(l.alpha, v.alpha, 4.0 * o.film_thickness / Dh);
  w.w1 = ww.w1;
  w.w2 = ww.w2;
  w.hc1 = convective_htc(l, Dh, o.nusselt);
  w.hc2 = convective_htc(v, Dh, o.nusselt);
  w.delta = onset_superheat(o.onset, o.contact_angle_deg, sat.sigma, sat.T, w.hc1, l.lambda, sat.hfg(), v.rho);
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
  // An input can be finite and admissible while an intermediate overflows or underflows
  // (e.g. mu_1 = 1e-30, sigma = 1e-300, T_w = 1e150). A non-finite returned value is the exact
  // condition, with no threshold (ADR 0074 §2): the result is invalid, never a NaN residual.
  if (!result_finite(r)) {
    r.status.status = euler::eos_status::invalid;
    r.status.reason = "non-finite result";
  }
  return r;
}

}  // namespace stdg::closures
