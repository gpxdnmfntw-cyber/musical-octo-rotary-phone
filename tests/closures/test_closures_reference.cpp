// WP-CLOS (issue #92): the closure kernels against the T9 reference implementation and the
// numbers T9 prints (PR #120 at e1a0bac: figures with the full R15-11 conductivity, rounded
// once, ADR 0075; friction with churchill_colebrook, ADR 0074 §4).
//
// (1) Formula level: identical inputs into the C++ kernels and into t9_common.py
//     (tools/closures/t9_reference.py prints the values pasted below). Agreement to rounding:
//     the bound is 2^8 unit round-offs relative, an operation-count bound by inspection (at
//     most 40 roundings per value, pow/exp/log counted as a few each) times a condition factor
//     of at most 6 (|m ln x| <= 6 for the power laws at these inputs, the largest exponent
//     amplification). A wrong formula is wrong by far more.
// (2) Re-derived T9 figures: the C++ kernels with IF97 (stdg::eos::if97) and the transport
//     properties of stdg::eos::transport reproduce what T9 prints, to the rounding of the
//     printed value (half a unit in its last digit). No other tolerance is used.
// (3) IAPWS R1-76(2014): surface tension against column 4 of Table 1 of the release, to the
//     rounding of the printed value (0.005 mN/m).

#include <cmath>
#include <cstdio>
#include <cstring>

#include "closures_test_util.hpp"

using namespace stdg;
using namespace stdg::closures;
using namespace stdg::closures::test;

namespace {

constexpr real formula_tol = 256 * eps;

/// |a - b| <= tol |b| with a printout.
bool rel_ok(const char* what, real a, real b, real tol) {
  const real d = std::abs(a - b) / std::abs(b);
  std::printf("  %-34s C++ %.17g  ref %.17g  rel %.1e\n", what, a, b, d);
  return d <= tol;
}

/// |a - printed| <= half a unit in the last printed digit.
bool printed_ok(const char* what, real a, real printed, real unit) {
  const bool ok = std::abs(a - printed) <= 0.5 * unit;
  std::printf("  %-52s %.6f  (printed %g)%s\n", what, a, printed, ok ? "" : "  <-- outside the printed rounding");
  return ok;
}

}  // namespace

// ---- (1) formula level ------------------------------------------------------------------

STDG_TEST(boiling_laws_against_t9_common) {
  struct Ref {
    boiling_law law;
    real p, B, m;
  };
  const Ref refs[] = {
      {boiling_law::gorenflo, 1e6, 95.736251368296692, 3.4648630606051403},
      {boiling_law::thom, 1e6, 2453.0217516298567, 2},
      {boiling_law::jens_lottes, 1e6, 4.8683248647658885, 4},
      {boiling_law::gorenflo, 6.895e6, 3615.4536639087601, 2.8411515998166288},
      {boiling_law::thom, 6.895e6, 9511.4187109057566, 2},
      {boiling_law::jens_lottes, 6.895e6, 217.61743507137484, 4},
      {boiling_law::gorenflo, 15e6, 57703.785584662321, 2.6100960412863907},
      {boiling_law::thom, 15e6, 61295.806870995861, 2},
      {boiling_law::jens_lottes, 15e6, 40429.712651763359, 4},
  };
  for (const Ref& r : refs) {
    const auto c = nucleate_coefficients(r.law, r.p);
    char buf[64];
    std::snprintf(buf, sizeof buf, "B %s %.4g Pa", to_string(r.law), r.p);
    STDG_CHECK(rel_ok(buf, c.B(), r.B, formula_tol));
    STDG_CHECK(rel_ok("  m", c.m, r.m, formula_tol));
    // T9 §3.3: m >= 2 (C^1 at onset); q = B dT^m
    STDG_CHECK(c.m >= 2);
    STDG_CHECK(rel_ok("  q(3 K)", nucleate_flux(c, 3.0), r.B * std::pow(3.0, r.m), formula_tol));
  }
  STDG_CHECK(nucleate_flux(nucleate_coefficients(boiling_law::gorenflo, 6.895e6), -0.5) == 0.0);
}

STDG_TEST(wall_heat_partition_against_t9_common) {
  const real Tw = 561.3, T1 = 557.2, T2 = 558.4, Ts = 557.96, hc1 = 2.1e4, hc2 = 3.4e3, a1 = 0.35, Dh = 0.0183;
  const real sig = 0.0179, k1 = 0.57, hfg = 1.5e6, rho2 = 36.0;
  const auto w = wall_weights(a1, 1 - a1, 4 * 25e-6 / Dh);
  STDG_CHECK(rel_ok("w1", w.w1, 0.98462720983858565, formula_tol));
  STDG_CHECK(rel_ok("w2", w.w2, 0.0099923136049193291, formula_tol));
  const real delta = onset_superheat(onset_model::davis_anderson, 90.0, sig, Ts, hc1, k1, hfg, rho2);
  STDG_CHECK(rel_ok("delta", delta, 0.054512583235867461, formula_tol));
  const auto f = wall_heat_partition(Tw, T1, T2, Ts, hc1, hc2, w, nucleate_coefficients(boiling_law::gorenflo, 6.895e6), delta);
  STDG_CHECK(rel_ok("q1", f.to_liquid, 16823.715102089485, formula_tol));
  STDG_CHECK(rel_ok("q2", f.to_vapour, 98.524212144503821, formula_tol));
  STDG_CHECK(rel_ok("qe", f.to_evaporation, 177468.73106428087, formula_tol));
}

STDG_TEST(friction_drag_conductances_against_t9_common) {
  const real Dh = 0.0183, sig = 0.0179;
  phase_point<real> l, v;
  l.alpha = 0.4;
  v.alpha = 0.6;
  l.rho = 740.0;
  v.rho = 36.0;
  l.u = 1.6;
  v.u = 2.3;
  l.mu = 9.1e-5;
  v.mu = 1.9e-5;
  // t9_common.wall_friction uses churchill_colebrook, the default of T9-D7 (D33, ADR 0074 §4).
  // The Colebrook root is iterated in both (monotone Newton, same scheme); the bound covers it.
  const euler::friction_options dflt{};
  STDG_CHECK(dflt.correlation == euler::friction_correlation::churchill_colebrook);
  STDG_CHECK(rel_ok("tau1 (churchill_colebrook)", wall_friction(l, Dh, 1.3, 0.0, dflt), -406.84350096206981, formula_tol));
  STDG_CHECK(rel_ok("tau2 (churchill_colebrook)", wall_friction(v, Dh, 1.3, 0.0, dflt), -76.581771049318931, formula_tol));
  for (const drift_model dm : {drift_model::bundle_bestion, drift_model::pipe_ishii}) {
    const auto dv = drift(dm, l.rho, v.rho, sig, Dh);
    const real Ci = drag_coefficient(l.alpha, v.alpha, l.rho, v.rho, dv);
    STDG_CHECK(rel_ok(dm == drift_model::bundle_bestion ? "C_i bundle" : "C_i pipe", Ci,
                      dm == drift_model::bundle_bestion ? 3103.1498364482204 : 9789.5907730039035, formula_tol));
  }
  // conductances: t9_common takes Pr; here Pr = mu c_p / lambda with c_p = Pr lambda / mu
  // (two more roundings).
  l.lambda = 0.57;
  v.lambda = 0.062;
  l.cp = 0.87 * l.lambda / l.mu;
  v.cp = 1.6 * v.lambda / v.mu;
  l.u = 0.0;
  v.u = 0.7;
  const auto H = interphase_conductances(interphase_nusselt::ranz_marshall_power_mean, l, v, sig, 2.0);
  STDG_CHECK(rel_ok("H1", H.H1, 2767539.9459571303, formula_tol));
  STDG_CHECK(rel_ok("H2", H.H2, 259551.96357215731, formula_tol));
  saturation_point<real> sat;
  sat.T = 557.96;
  sat.h1 = 1.2e6;
  sat.h2 = 1.2e6 + 1.5e6;
  const auto r = rates_from_conductances(H, sat);
  STDG_CHECK(rel_ok("K^T", r.KT, 237297.1976755255, formula_tol));
  STDG_CHECK(rel_ok("nu", r.nu, 0.41884103145741458, formula_tol));
  STDG_CHECK(rel_ok("omega", r.omega, 0.085743007258909959, formula_tol));
}

// ---- (2) re-derived T9 figures ---------------------------------------------------------

namespace {
constexpr real P_SG = 6.895e6;               // F4
constexpr real Q_AVG = 2001.7e6 / 15205.0;   // F1 / area per SG
}  // namespace

// T9 Def. 2.2 check: dT_s/dp_1, dT_s/dp_2 at p_1 = 6.895 MPa, p_2 = p_1 + 0.5 bar
// (t9_smoothness.py), printed -4.9986e-7 and 1.0227e-5 K/Pa; and T_s = 557.96 K at p_1 = p_2.
STDG_TEST(saturation_pair_t9_figures) {
  saturation_solution z;
  (void)if97_saturation<real>(P_SG, P_SG + 0.5e5, &z);
  STDG_CHECK(printed_ok("dTs/dp1 [1e-7 K/Pa] (Def. 2.2)", z.dT_dp1 * 1e7, -4.9986, 1e-4));
  STDG_CHECK(printed_ok("dTs/dp2 [1e-5 K/Pa] (Def. 2.2)", z.dT_dp2 * 1e5, 1.0227, 1e-4));
  const auto s = if97_saturation<real>(P_SG, P_SG, &z);
  STDG_CHECK(printed_ok("T_s(6.895 MPa) [K] (t9_correlations)", s.T, 557.96, 1e-2));
  std::printf("  T_s = %.10f K (t9_common: 557.9594729680), %d Newton steps; region-4 T_s %.10f K\n", s.T,
              z.iterations, eos::if97::Tsat(P_SG));
}

// T9 §3.3 table: boiling coefficient q/dT [kW/m^2K] at 6.895 MPa.
STDG_TEST(boiling_coefficient_table) {
  const real qs[] = {5.0e4, Q_AVG, 3.0e5};
  const real printed[3][3] = {{19.8, 21.8, 12.8}, {37.1, 35.4, 26.5}, {63.3, 53.4, 49.2}};
  const boiling_law laws[] = {boiling_law::gorenflo, boiling_law::thom, boiling_law::jens_lottes};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const auto c = nucleate_coefficients(laws[j], P_SG);
      const real dT = std::pow(qs[i] / c.B(), 1.0 / c.m);
      char buf[96];
      std::snprintf(buf, sizeof buf, "%s, q = %.1f kW/m2", to_string(laws[j]), qs[i] / 1e3);
      STDG_CHECK(printed_ok(buf, qs[i] / dT / 1e3, printed[i][j], 0.1));
    }
  // T9 §3.3: m >= 2.61 (Gorenflo), 2, 4 over 1-15 MPa
  real mmin = 10;
  for (int k = 0; k <= 56; ++k) mmin = std::min(mmin, value(nucleate_coefficients(boiling_law::gorenflo, 1e6 + k * 0.25e6).m));
  STDG_CHECK(printed_ok("min Gorenflo exponent m over 1-15 MPa", mmin, 2.61, 0.01));
  // Gorenflo reference point: h(q0 = 20 kW/m2, p_r = 0.1) = h0 F_P(0.1) (t9_correlations: 5586.7)
  const auto g = nucleate_coefficients(boiling_law::gorenflo, 0.1 * p_critical);
  const real dT0 = std::pow(20000.0 / g.B(), 1.0 / g.m);
  STDG_CHECK(printed_ok("Gorenflo h(20 kW/m2, p_r = 0.1) [W/m2K]", 20000.0 / dT0, 5586.7, 0.1));
  // Jens-Lottes SI conversion: 9.209 K at 1 MW/m2, 62 bar (T9 Def. 3.2)
  const auto jl = nucleate_coefficients(boiling_law::jens_lottes, 62.0e5);
  STDG_CHECK(printed_ok("Jens-Lottes dT at 1 MW/m2, 62 bar [K]", std::pow(1e6 / jl.B(), 0.25), 9.209, 1e-3));
}

// T9 Remark 3.5: Davis-Anderson onset superheat for the full flux 0.358, 0.580, 0.876 K at 50,
// 132, 300 kW/m2, the Gorenflo flux there 0.39, 0.58, 0.83 % of the wall flux; and T9 §3.4:
// delta of psi_delta (convective flux h_c dT) is 0.03-0.04 K in the SG bundle.
// The full R15-11 conductivity (lambda_2 included) is asserted (ADR 0075); the values with
// lambda_0 lambda_1 only (T9 before ADR 0075) are printed for the record.
STDG_TEST(onset_superheat_t9_figures) {
  const auto sat = if97_saturation<real>(P_SG, P_SG);
  const auto L = if97_phase(true, 1.0, P_SG, sat.T, 0.0);
  const auto V = if97_phase(false, 1.0, P_SG, sat.T, 0.0);
  const auto Lf = if97_phase(true, 1.0, P_SG, sat.T, 0.0, false);
  const real hfg = sat.hfg();
  const auto g = nucleate_coefficients(boiling_law::gorenflo, P_SG);
  const real qs[] = {5.0e4, Q_AVG, 3.0e5};
  const real dT_printed[] = {0.358, 0.580, 0.876}, frac_printed[] = {0.39, 0.58, 0.83};
  for (int i = 0; i < 3; ++i) {
    // the onset superheat at full flux q: dT^2 = 8 sigma T_s q / (lambda_1 h_fg rho_2), i.e.
    // delta(h_c) of Def. 3.3 with h_c = q / dT.
    const real dT = std::sqrt(8 * sat.sigma * sat.T * qs[i] / (L.lambda * hfg * V.rho));
    STDG_CHECK_CLOSE(onset_superheat(onset_model::davis_anderson, 90.0, sat.sigma, sat.T, qs[i] / dT, L.lambda, hfg, V.rho),
                     dT, 8 * eps * dT);
    char buf[80];
    std::snprintf(buf, sizeof buf, "onset superheat at %.0f kW/m2 [K]", qs[i] / 1e3);
    STDG_CHECK(printed_ok(buf, dT, dT_printed[i], 0.001));
    std::snprintf(buf, sizeof buf, "  Gorenflo flux there [%% of q]");
    STDG_CHECK(printed_ok(buf, 100 * nucleate_flux(g, dT) / qs[i], frac_printed[i], 0.01));
    const real dTf = std::sqrt(8 * sat.sigma * sat.T * qs[i] / (Lf.lambda * hfg * V.rho));
    std::printf("    without lambda_2 (lambda_1 %.5f instead of %.5f W/mK): onset superheat %.4f K, flux %.3f %%\n", Lf.lambda,
                L.lambda, dTf, 100 * nucleate_flux(g, dTf) / qs[i]);
  }
  // delta of psi at the SG bundle: h_c of the liquid at 1.6 m/s (the state of T9 §7.2).
  const real Dh = 18.29e-3;
  const auto L16 = if97_phase(true, 1.0, P_SG, sat.T, 1.6);
  const real hc = convective_htc(L16, Dh, secondary_nusselt());
  const real delta = onset_superheat(onset_model::davis_anderson, 90.0, sat.sigma, sat.T, hc, L16.lambda, hfg, V.rho);
  std::printf("  h_c(1.6 m/s) = %.1f W/m2K, delta = %.4f K (T9 §3.4: 0.03-0.04 K)\n", hc, delta);
  STDG_CHECK(delta >= 0.03 - 0.005 && delta <= 0.04 + 0.005);
}

// T9 §3.2: phase-velocity enhancement ((1 - x)/(1 - alpha))^0.8 and §4 table, column T9-D7
// (Phi = 1, the default friction factor churchill_colebrook, D33; T9 regenerated the table
// with it, ADR 0074 §4, ADR 0075 §3), with the void of the drift-flux relation
// implied by this drag law (fully developed, no wall shear: C_i u_r^2 = alpha_1 alpha_2 g drho).
STDG_TEST(friction_multiplier_table) {
  const auto sat = if97_saturation<real>(P_SG, P_SG);
  const real G = 630.0, Dh = 0.0183;
  auto L = if97_phase(true, 1.0, P_SG, sat.T, 0.0);
  auto V = if97_phase(false, 1.0, P_SG, sat.T, 0.0);
  const auto dv = drift(drift_model::bundle_bestion, L.rho, V.rho, sat.sigma, Dh);
  const euler::friction_options fo{};  // the default, churchill_colebrook
  const real xs[] = {0.02, 0.05, 0.1, 0.2, 0.3};
  const real alpha_printed[] = {0.229, 0.435, 0.626, 0.806, 0.883};
  const real phi_printed[] = {1.23, 1.57, 2.17, 3.50, 4.90};
  const real enh_printed[] = {1.21, 1.51, 2.02, 3.10, 4.20};
  L.u = G / L.rho;
  L.alpha = 1.0;
  const real dp_lo = -wall_friction(L, Dh, 1.0, 0.0, fo);
  for (int i = 0; i < 5; ++i) {
    const real x = xs[i], jg = G * x / V.rho, jl = G * (1 - x) / L.rho;
    // alpha (alpha j + alpha_1 u_r) = alpha jg with the drag's drift velocity; bisection to
    // the last bit (the function is increasing in alpha)
    real lo = 0, hi = 1;
    while (true) {
      const real a = 0.5 * (lo + hi);
      if (!(a > lo && a < hi)) break;
      const real a1 = 1 - a;
      const real Vd = a1 / std::sqrt(a1 * a1 / (dv.Vgj * dv.Vgj) + a * a / (dv.Vdj * dv.Vdj));
      ((a * ((jg + jl) + Vd) - jg) < 0 ? lo : hi) = a;
    }
    const real a = 0.5 * (lo + hi);
    phase_point<real> l = L, v = V;
    l.alpha = 1 - a;
    v.alpha = a;
    l.u = jl / (1 - a);
    v.u = jg / a;
    const real phi2 = -(wall_friction(l, Dh, 1.0, 0.0, fo) + wall_friction(v, Dh, 1.0, 0.0, fo)) / dp_lo;
    // the drift velocity used above is the one of this drag law: C_i u_r^2 = alpha_1 alpha_2 g drho
    // at u_r = V_d / alpha_1 (T9 Def. 5.1), to rounding (16 roundings)
    const real Ci = drag_coefficient(l.alpha, v.alpha, l.rho, v.rho, dv);
    const real a1 = 1 - a;
    const real ur = 1 / std::sqrt(a1 * a1 / (dv.Vgj * dv.Vgj) + a * a / (dv.Vdj * dv.Vdj));
    const real balance = a1 * a * standard_gravity * (l.rho - v.rho);
    STDG_CHECK_CLOSE(Ci * ur * ur, balance, 16 * eps * balance);
    char buf[64];
    std::snprintf(buf, sizeof buf, "x = %.2f: void", x);
    STDG_CHECK(printed_ok(buf, a, alpha_printed[i], 1e-3));
    std::snprintf(buf, sizeof buf, "x = %.2f: phi_lo^2 (T9-D7, Phi = 1)", x);
    STDG_CHECK(printed_ok(buf, phi2, phi_printed[i], 1e-2));
    std::snprintf(buf, sizeof buf, "x = %.2f: phase-velocity enhancement", x);
    STDG_CHECK(printed_ok(buf, std::pow((1 - x) / (1 - a), 0.8), enh_printed[i], 1e-2));
  }
}

// ---- (3) IAPWS R1-76(2014) ---------------------------------------------------------------

STDG_TEST(surface_tension_iapws_r1_76) {
  // Table 1, column 4 (calculated), mN/m
  const real t[] = {0.01, 100, 200, 250, 280, 300, 350, 370};
  const real s[] = {75.65, 58.91, 37.67, 26.04, 18.99, 14.36, 3.67, 0.39};
  for (int i = 0; i < 8; ++i) {
    char buf[48];
    std::snprintf(buf, sizeof buf, "sigma(%.2f C) [mN/m]", t[i]);
    STDG_CHECK(printed_ok(buf, 1e3 * surface_tension(t[i] + 273.15), s[i], 0.01));
  }
}

int main() { return stdg::test::run_all(); }
