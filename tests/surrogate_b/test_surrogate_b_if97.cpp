// Candidate (B) runtime EOS against the IF97 reference: accuracy within the tolerances
// carried in the table header, convergence with the degree, status behaviour, round trip.
// WP L2-C (issue #54).

#include <cmath>
#include <utility>
#include <vector>
#include <cstdio>

#include "surrogate_b_test_tables.hpp"
#include "test_util.hpp"

using namespace sbt;

namespace {

void check_table(const char* name, const sb::phase_table& t, if97::Equation eq) {
  for (std::size_t i = 0; i < t.patches.size(); ++i) {
    // States independent of the builder's (different seed).
    const errors m = measure(t, i, eq, 977 + i, 2000);
    std::printf("  %s patch %zu (%zu x %zu terms): dT %.2e K, dp/(rho c2) %.2e, dc2/c2 %.2e, dcv/cv %.2e\n",
                name, i, t.patches[i].nx, t.patches[i].ny, m.T, m.p, m.c2, m.cv);
    STDG_CHECK(m.T <= t.tol.T_abs);
    STDG_CHECK(m.p <= t.tol.p_rel_rc2);
    STDG_CHECK(m.c2 <= t.tol.c2_rel);
    STDG_CHECK(m.cv <= t.tol.cv_rel);
  }
}

}  // namespace

STDG_TEST(if97_consistency_within_header_tolerances) {
  check_table("liquid", liquid_table(), if97::Equation::region1);
  check_table("vapour", vapour_table(), if97::Equation::region2);
  check_table("region3", region3_table(), if97::Equation::region3);
}

STDG_TEST(errors_decrease_with_degree) {
  // Spectral convergence: each step of the ladder reduces every error until round-off.
  const auto run = [](const sb::phase_table& t, if97::Equation eq) { return measure(t, 0, eq, 4242, 500); };
  const errors a = run(vapour_table(9), if97::Equation::region2);
  const errors b = run(vapour_table(17), if97::Equation::region2);
  STDG_CHECK(b.T < a.T && b.p < a.p && b.c2 < a.c2 && b.cv < a.cv);
  const errors c = run(liquid_table(9), if97::Equation::region1);
  const errors d = run(liquid_table(17), if97::Equation::region1);
  STDG_CHECK(d.T < c.T && d.p < c.p && d.c2 < c.c2 && d.cv < c.cv);
}

STDG_TEST(region3_native_form_reproduced) {
  // f(rho, T) is the native form of region 3: with the logarithm carried the remainder is
  // a polynomial of degree 11 in rho, so 13 terms in rho represent it exactly and the
  // error is that of the temperature direction alone (T3 Sect. 8.2).
  const errors m = measure(region3_table(25), 0, if97::Equation::region3, 11, 500);
  std::printf("  region 3, 13 x 25 terms: dT %.2e K, dp/(rho c2) %.2e\n", m.T, m.p);
  STDG_CHECK(m.T < 1e-3 * t3_tolerances().T_abs);
  STDG_CHECK(m.p < 1e-3 * t3_tolerances().p_rel_rc2);
}

STDG_TEST(round_trip_energy) {
  // e -> T -> e_B(rho, T): the defect is round-off of e (printed; of the order of a unit
  // in the last place of the terms f and T f_T that form it).
  const sb::phase_table t = vapour_table();
  const sb::helmholtz_eos eos(t);
  uniform rnd(5);
  real worst = 0;
  for (int k = 0; k < 2000; ++k) {
    real rho = 0, T = 0;
    physical(t.patches[0], rnd(-1, 1), rnd(-1, 1), rho, T);
    const sb::natural_state<real> n = eos.natural(rho, T);
    STDG_CHECK(n.st == sb::status::in_table);
    const sb::state<real> s = eos.eval(rho, n.e);
    STDG_CHECK(s.st == sb::status::in_table);
    const real scale = std::abs(n.f) + std::abs(T * n.s);
    worst = std::max(worst, std::abs(s.e_defect) / scale);
  }
  std::printf("  largest |e_B(rho,T) - e| / (|f| + |T s|): %.2e\n", worst);
  STDG_CHECK(worst <= std::sqrt(std::numeric_limits<real>::epsilon()));
}

STDG_TEST(status_in_table_extended_invalid) {
  const sb::phase_table t = vapour_table();
  const sb::helmholtz_eos eos(t);
  const sb::patch& P = t.patches[0];
  // Along the temperature (sheared) direction and along the density direction: inside,
  // inside the declared extension, beyond it.
  for (const real u : {-0.3, 0.0, 0.7}) {
    for (const real sgn : {-1.0, 1.0}) {
      real rho = 0, T = 0;
      physical(P, sgn * 0.99, u, rho, T);
      STDG_CHECK(eos.natural(rho, T).st == sb::status::in_table);
      physical(P, sgn * (1 + 0.5 * P.dmax_x), u, rho, T);
      const sb::natural_state<real> ext = eos.natural(rho, T);
      STDG_CHECK(ext.st == sb::status::extended);
      STDG_CHECK(std::isfinite(ext.p) && ext.T > 0 && ext.c2 > 0 && ext.cv > 0);
      // (rho, e) evaluation at the energy of the extended state returns that state.
      const sb::state<real> se = eos.eval(rho, ext.e);
      STDG_CHECK(se.st == sb::status::extended);
      STDG_CHECK_CLOSE(se.T, T, 1e-9 * T);
      physical(P, sgn * (1 + 1.01 * P.dmax_x), u, rho, T);
      const sb::natural_state<real> out = eos.natural(rho, T);
      STDG_CHECK(out.st == sb::status::invalid);
      STDG_CHECK(std::isnan(out.p) && std::isnan(out.e) && std::isnan(out.c2) && std::isnan(out.p_rho));
    }
  }
  for (const real sgn : {-1.0, 1.0}) {
    real rho = 0, T = 0;
    physical(P, 0.2, sgn, rho, T);  // on the edge: still in the table
    STDG_CHECK(eos.natural(rho, T).st == sb::status::in_table);
    const real q0 = P.u0 + P.hu * sgn * (1 + 0.5 * P.dmax_u);
    STDG_CHECK(eos.natural(std::exp(q0), T).st == sb::status::extended);
    const real q1 = P.u0 + P.hu * sgn * (1 + 1.01 * P.dmax_u);
    STDG_CHECK(eos.natural(std::exp(q1), T).st == sb::status::invalid);
    STDG_CHECK(eos.eval(std::exp(q1), 2.6e6).st == sb::status::invalid);
  }
  // Non-physical input.
  STDG_CHECK(eos.natural(-1.0, 500.0).st == sb::status::invalid);
  STDG_CHECK(eos.natural(1.0, -5.0).st == sb::status::invalid);
  STDG_CHECK(eos.natural(std::nan(""), 500.0).st == sb::status::invalid);
  STDG_CHECK(eos.eval(1.0, std::nan("")).st == sb::status::invalid);
  // No solution of e_B(rho, T) = e on the declared set: energies far below / above the
  // band. No clipped temperature is returned.
  for (const real e : {1.0e6, 5.0e6}) {
    const sb::state<real> s = eos.eval(2.0, e);
    STDG_CHECK(s.st == sb::status::invalid);
    STDG_CHECK(std::isnan(s.T) && std::isnan(s.p) && std::isnan(s.p_e));
    STDG_CHECK(eos.pressure(2.0, e).st == sb::status::invalid);
  }
  // The same from a warm start.
  STDG_CHECK(eos.eval(2.0, 1.0e6, 600.0).st == sb::status::invalid);
}

STDG_TEST(blend_zone_is_smooth_and_valid) {
  // Across both ends of the blend band the table is one C^3 function: every output of the
  // (rho, e) evaluation, including the second derivatives of p, is continuous.
  const sb::phase_table t = liquid_table();
  const sb::helmholtz_eos eos(t);
  for (const real Tb : {t.bands[0].lo, t.bands[0].hi}) {
    real rho = 0, T = 0;
    physical(t.patches[0], 0.1, (Tb - t.patches[0].u0) / t.patches[0].hu, rho, T);
    const real d = 1e-7 * (t.bands[0].hi - t.bands[0].lo);
    const sb::natural_state<real> a = eos.natural(rho, Tb - d);
    const sb::natural_state<real> b = eos.natural(rho, Tb + d);
    STDG_CHECK(a.st == sb::status::in_table && b.st == sb::status::in_table);
    // Differences are those of a smooth function over 2 d (bounded by a few times the
    // derivative), far below any jump of the unblended patches.
    STDG_CHECK_CLOSE(a.p, b.p, 4 * d * std::abs(a.p_T));
    STDG_CHECK_CLOSE(a.e, b.e, 4 * d * a.cv);
    STDG_CHECK_CLOSE(a.c2, b.c2, 4 * d * std::abs(a.c2_T) + 1e-12 * a.c2);
    STDG_CHECK_CLOSE(a.p_TT, b.p_TT, 1e-4 * std::abs(a.p_TT));
    STDG_CHECK_CLOSE(a.c2_T, b.c2_T, 1e-4 * std::abs(a.c2_T));
  }
  // Inside the band: valid, between the two equations' values is not required (R9.6), but
  // the state must be admissible and reproduce e.
  real rho = 0, T = 0;
  physical(t.patches[0], -0.2, (390.0 - t.patches[0].u0) / t.patches[0].hu, rho, T);
  const sb::natural_state<real> n = eos.natural(rho, 390.0);
  STDG_CHECK(n.st == sb::status::in_table && n.cv > 0 && n.c2 > 0);
  const sb::state<real> s = eos.eval(rho, n.e);
  STDG_CHECK(s.st == sb::status::in_table);
  STDG_CHECK_CLOSE(s.T, 390.0, 1e-9);
}

STDG_TEST(internal_energy_inverse) {
  // e(rho, p) is the inverse of p(rho, e) (L1-A concept), on the three tables.
  for (const sb::phase_table& t : {liquid_table(), vapour_table(), region3_table()}) {
    const sb::helmholtz_eos eos(t);
    uniform rnd(31);
    for (int k = 0; k < 200; ++k) {
      real rho = 0, T = 0;
      physical(t.patches[0], rnd(-0.95, 0.95), rnd(-0.95, 0.95), rho, T);
      const sb::natural_state<real> n = eos.natural(rho, T);
      if (n.st != sb::status::in_table) continue;
      const real e = eos.internal_energy(rho, n.p);
      STDG_CHECK(std::isfinite(e));
      const sb::pressure_point pp = eos.pressure(rho, e);
      STDG_CHECK(pp.st != sb::status::invalid);
      STDG_CHECK_CLOSE(pp.p, n.p, 1e-9 * rho * n.c2);
    }
  }
}

STDG_TEST(pressure_inverse_near_the_density_maximum) {
  // Review B2 of PR #83: near the density maximum (dp/dT)_rho changes sign and p_B(rho, .)
  // = p has two in_table solutions. The inverse is then invalid (internal_energy NaN) and
  // lists both; one is the IF97 temperature. Away from it the inverse is unique.
  const sb::phase_table t = cold_liquid_table();
  const sb::helmholtz_eos eos(t);
  for (const auto& [p, T] : std::vector<std::pair<real, real>>{
           {0.1e6, 273.5}, {0.1e6, 275.0}, {0.1e6, 276.0}, {1e6, 273.5}, {5e6, 273.5}, {5e6, 275.0}}) {
    const real rho = if97::evaluate_pT(if97::Equation::region1, p, T).value().props.rho;
    const sb::pressure_inverse inv = eos.inverse_pressure(rho, p);
    std::printf("  p %.1f MPa, T %.1f K: %d solutions", p / 1e6, T, inv.roots);
    for (std::size_t k = 0; k < inv.listed; ++k) std::printf(" %.4f K (%d)", inv.solutions[k], static_cast<int>(inv.statuses[k]));
    std::printf("\n");
    STDG_CHECK(inv.st == sb::status::invalid && std::isnan(inv.e) && std::isnan(eos.internal_energy(rho, p)));
    STDG_CHECK(inv.roots == 2 && inv.listed == 2);
    STDG_CHECK(inv.statuses[0] == sb::status::in_table && inv.statuses[1] == sb::status::in_table);
    STDG_CHECK(std::abs(inv.solutions[0] - T) <= t.tol.T_abs);  // the lower one
    STDG_CHECK(inv.solutions[1] > 277.0);
  }
  for (const auto& [p, T] : std::vector<std::pair<real, real>>{{0.1e6, 300.0}, {5e6, 310.0}, {9e6, 285.0}}) {
    const real rho = if97::evaluate_pT(if97::Equation::region1, p, T).value().props.rho;
    const sb::pressure_inverse inv = eos.inverse_pressure(rho, p);
    STDG_CHECK(inv.st == sb::status::in_table);
    STDG_CHECK(std::abs(inv.T - T) <= t.tol.T_abs);
    STDG_CHECK_CLOSE(eos.pressure(rho, inv.e).p, p, 1e-9 * p);
  }
}

int main() { return stdg::test::run_all(); }
