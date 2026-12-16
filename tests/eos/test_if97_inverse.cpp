// Inverse problems, saturation states, validity flags and error reporting of the IF97
// reference implementation.

#include <cmath>
#include <cstdio>
#include <limits>

#include "stdg/eos/if97/if97.hpp"
#include "test_util.hpp"

using namespace stdg::eos;
using namespace stdg::eos::if97;

namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();
}

STDG_TEST(gibbs_regions_rho_T_roundtrip) {
  // (p,T) -> rho -> p(rho,T) by the inner Newton iteration, on grids in each region.
  int n = 0, max_it = 0;
  double worst_v = 0.0;
  auto check = [&](Equation eq, double p, double T) {
    const auto a = evaluate_pT(eq, p, T);
    STDG_CHECK(a.has_value());
    if (!a) return;
    const auto b = evaluate_rhoT(eq, a->props.rho, T);
    STDG_CHECK(b.has_value());
    if (!b) return;
    ++n;
    max_it = std::max(max_it, b->iterations);
    const double rv = std::abs(a->props.rho * b->props.v - 1.0);
    worst_v = std::max(worst_v, rv);
    // Bound = evaluation noise of v from the basic equations: up to 1.2e-13 relative
    // for region 1 near 623 K (cancellation among the high-order terms), ~1e-16 for
    // the gas regions.
    STDG_CHECK(rv <= 2e-13);
    // p is recovered to within its conditioning, rho (dp/drho)_T * (few eps).
    STDG_CHECK_CLOSE(b->props.p, p, 1e-13 * p + 8 * eps * a->props.rho * a->props.dpdrho_T);
    STDG_CHECK(b->validity == a->validity);
  };
  for (double T = 273.15; T <= 623.15; T += 25)
    for (double f = 0.0; f <= 1.0; f += 0.2) check(Equation::region1, psat(T) + f * (p_max - psat(T)), T);
  for (double T = 273.15; T <= 1073.15; T += 40) {
    const double pm = T <= T_13 ? psat(T) : (T <= T_23_max ? p_b23(T) : p_max);
    for (double f = 1e-6; f <= 1.0; f *= 10) check(Equation::region2, f * pm, T);
  }
  for (double T = 1073.15; T <= 2273.15; T += 200)
    for (double p = 1e3; p <= 50e6; p *= 7) check(Equation::region5, p, T);
  for (double p = 1e4; p <= 10e6; p *= 3) check(Equation::region2_meta, p, Tsat(p) - 5.0);
  std::printf("  %d states, max |rho v - 1| = %.2e, max iterations %d\n", n, worst_v, max_it);
}

STDG_TEST(region3_rho_pT_roundtrip_and_branches) {
  for (double T = 623.15; T <= 863.15; T += 10) {
    for (double rho = 120; rho <= 760; rho += 40) {
      const auto a = evaluate_rhoT(Equation::region3, rho, T);
      STDG_CHECK(a.has_value());
      if (!a || a->validity != Validity::stable) continue;
      const auto b = evaluate_pT(Equation::region3, a->props.p, T);
      STDG_CHECK(b.has_value());
      if (b) STDG_CHECK_CLOSE(b->props.rho, rho, 1e-12 * rho);
    }
  }
  // Subcritical: at p_s(T) the liquid and vapour branches give different densities.
  const double T = 640.0, ps = psat(T);
  const auto l = evaluate_pT(Equation::region3, ps, T, Branch::liquid);
  const auto v = evaluate_pT(Equation::region3, ps, T, Branch::vapour);
  STDG_CHECK(l && v);
  if (l && v) {
    STDG_CHECK(l->props.rho > rhoc && v->props.rho < rhoc);
    STDG_CHECK(l->validity == Validity::stable && v->validity == Validity::stable);
  }
  // Metastable liquid (p slightly below p_s on the liquid branch) and vapour.
  const auto ml = evaluate_pT(Equation::region3, 0.98 * ps, T, Branch::liquid);
  const auto mv = evaluate_pT(Equation::region3, 1.005 * ps, T, Branch::vapour);
  STDG_CHECK(ml && ml->validity == Validity::metastable && ml->props.rho > rhoc);
  STDG_CHECK(mv && mv->validity == Validity::metastable && mv->props.rho < rhoc);
  // Beyond the spinodal pressures of the region-3 equation at 640 K there is no root
  // on the requested branch (and the other branch's root must not be returned).
  STDG_CHECK(evaluate_pT(Equation::region3, 1.02 * ps, T, Branch::vapour).error() ==
             Error::no_solution);
  STDG_CHECK(evaluate_pT(Equation::region3, 0.95 * ps, T, Branch::liquid).error() ==
             Error::no_solution);
}

STDG_TEST(rho_e_roundtrip) {
  struct C {
    Equation eq;
    double rho, T;
  };
  const C cases[] = {{Equation::region1, 990, 320},  {Equation::region1, 700, 600},
                     {Equation::region2, 0.05, 300}, {Equation::region2, 80, 800},
                     {Equation::region2_meta, 5, 440}, {Equation::region3, 450, 660},
                     {Equation::region3, 150, 700},  {Equation::region5, 2.0, 1800}};
  for (const auto& c : cases) {
    const auto a = evaluate_rhoT(c.eq, c.rho, c.T);
    STDG_CHECK(a.has_value());
    if (!a) continue;
    const auto b = evaluate_rho_e(c.eq, c.rho, a->props.u);
    STDG_CHECK(b.has_value());
    if (!b) continue;
    STDG_CHECK_CLOSE(b->props.T, c.T, 1e-12 * c.T);
    STDG_CHECK_CLOSE(b->props.u, a->props.u, 1e-14 * std::abs(a->props.u) + 1e-9);
  }
}

STDG_TEST(saturation_states) {
  // IF97's regions 1/2/3 and the region-4 equation are consistent only within the
  // release's tolerances (e.g. |g' - g''| is not zero). Bounds below are the measured
  // maxima on a 0.25 K grid (identical with the iapws package: 11.53 J/kg at
  // 369.16 K; Clausius-Clapeyron 1.27e-3) with ~30 % margin, as regression checks.
  double dg = 0.0, cc = 0.0;
  for (double T = 273.16; T < 647.09; T += 0.25) {
    const auto s = saturation_T(T);
    STDG_CHECK(s.has_value());
    if (!s) continue;
    const Properties &l = s->liquid.props, &v = s->vapour.props;
    STDG_CHECK(l.rho > v.rho);
    STDG_CHECK(s->liquid.validity == Validity::stable);
    STDG_CHECK(s->vapour.validity == Validity::stable);
    STDG_CHECK_CLOSE(l.p, s->p, 1e-12 * s->p);
    STDG_CHECK_CLOSE(v.p, s->p, 1e-12 * s->p);
    dg = std::max(dg, std::abs(l.g - v.g));
    cc = std::max(cc, std::abs((v.h - l.h) / (T * (v.v - l.v)) / dpsat_dT(T) - 1.0));
  }
  std::printf("  max |g' - g''| = %.3f J/kg, max Clausius-Clapeyron defect = %.2e\n", dg, cc);
  STDG_CHECK(dg <= 15.0);
  STDG_CHECK(cc <= 1.7e-3);
  STDG_CHECK(saturation_T(Tc).error() == Error::out_of_domain);
  STDG_CHECK(saturation_T(270.0).error() == Error::out_of_domain);
}

STDG_TEST(region_boundary_consistency) {
  // Regression bounds (measured maxima x ~1.5) for the inconsistencies of IF97 along
  // the region boundaries T = 623.15 K (1/3), B23 (2/3) and T = 1073.15 K (2/5).
  double m13 = 0.0, m23 = 0.0, m25 = 0.0;
  for (double p = psat(T_13) * 1.0001; p <= p_max; p += 1e6) {
    const auto a = evaluate_pT(Equation::region1, p, T_13);
    const auto b = evaluate_pT(Equation::region3, p, T_13, Branch::liquid);
    STDG_CHECK(a && b);
    if (a && b) m13 = std::max(m13, std::abs(a->props.v / b->props.v - 1));
  }
  for (double T = T_13 + 1.0; T <= T_23_max; T += 5) {
    const double p = p_b23(T);
    const auto a = evaluate_pT(Equation::region2, p, T);
    const auto b = evaluate_pT(Equation::region3, p, T, Branch::vapour);
    STDG_CHECK(a && b);
    if (a && b) m23 = std::max(m23, std::abs(a->props.v / b->props.v - 1));
  }
  for (double p = 1e3; p <= p_max_5; p *= 1.5) {
    const auto a = evaluate_pT(Equation::region2, p, T_25);
    const auto b = evaluate_pT(Equation::region5, p, T_25);
    STDG_CHECK(a && b);
    if (a && b) m25 = std::max(m25, std::abs(a->props.v / b->props.v - 1));
  }
  std::printf("  max |dv/v|: 1/3 %.2e, 2/3 %.2e, 2/5 %.2e\n", m13, m23, m25);
  STDG_CHECK(m13 <= 6e-5);
  STDG_CHECK(m23 <= 4e-4);
  STDG_CHECK(m25 <= 1.3e-4);
}

STDG_TEST(validity_flags) {
  auto val = [](Equation eq, double p, double T) {
    const auto s = evaluate_pT(eq, p, T);
    return s ? s->validity : Validity::unstable;
  };
  STDG_CHECK(val(Equation::region1, 3e6, 300) == Validity::stable);
  STDG_CHECK(val(Equation::region1, 0.9 * psat(450), 450) == Validity::metastable);
  STDG_CHECK(val(Equation::region1, -10e6, 300) == Validity::metastable);
  STDG_CHECK(val(Equation::region1, 150e6, 300) == Validity::extrapolated);
  STDG_CHECK(val(Equation::region2, 1e5, 400) == Validity::stable);
  STDG_CHECK(val(Equation::region2, 1e6, 450) == Validity::metastable);
  STDG_CHECK(val(Equation::region2, 15e6, Tsat(15e6) - 2.0) == Validity::extrapolated);
  STDG_CHECK(val(Equation::region2_meta, 1e6, 450) == Validity::metastable);
  STDG_CHECK(val(Equation::region2_meta, 1e5, 400) == Validity::extrapolated);
  STDG_CHECK(val(Equation::region5, 1e6, 900) == Validity::extrapolated);
  STDG_CHECK(val(Equation::region5, 1e6, 1500) == Validity::stable);
  // Region 3 inside the spinodal: (dp/drho)_T < 0.
  const auto u = evaluate_rhoT(Equation::region3, 322.0, 640.0);
  STDG_CHECK(u && u->props.dpdrho_T < 0.0 && u->validity == Validity::unstable);
  // Far superheated liquid where the region-1 polynomial is still "stable" but
  // unphysical (rho ~ 375 kg/m^3 at 7.9 MPa, 620.8 K): not flagged metastable.
  const auto x = evaluate_pT(Equation::region1, 7.945e6, 620.77);
  STDG_CHECK(x && x->validity == Validity::extrapolated);
}

STDG_TEST(errors) {
  STDG_CHECK(evaluate_rhoT(Equation::region1, -1.0, 300).error() == Error::invalid_input);
  STDG_CHECK(evaluate_rhoT(Equation::region3, 300, std::nan("")).error() ==
             Error::invalid_input);
  STDG_CHECK(evaluate_pT(Equation::region2, 0.0, 300).error() == Error::invalid_input);
  // The region-1 polynomial stays mechanically stable down to ~ -390 MPa at 300 K
  // (rho ~ 300 kg/m^3), far beyond any physical liquid spinodal: such states are
  // returned but flagged extrapolated, never stable/metastable.
  const auto t = evaluate_rhoT(Equation::region1, 500.0, 300.0);
  STDG_CHECK(t && t->props.p < -300e6 && t->validity == Validity::extrapolated);
  // Region 1 has a pole at tau = 1.222 (T = 1134.2 K).
  STDG_CHECK(evaluate_pT(Equation::region1, 1e6, 1386.0 / 1.222).error() == Error::non_finite);
}

int main() { return stdg::test::run_all(); }
