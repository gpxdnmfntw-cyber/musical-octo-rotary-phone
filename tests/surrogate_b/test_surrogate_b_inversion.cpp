// Candidate (B) runtime EOS: the inner solve T(rho, e). Exact stopping conditions,
// failure modes, statelessness of the cold start, and the history dependence of the warm
// start (lead ruling 4 on PR #20). WP L2-C (issue #54).

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "surrogate_b_test_tables.hpp"
#include "stdg/eos/surrogate_b/euler_adapter.hpp"
#include "test_util.hpp"

using namespace sbt;

namespace {

const real eps = std::numeric_limits<real>::epsilon();

bool same_bits(real a, real b) { return std::memcmp(&a, &b, sizeof a) == 0; }

/// Distance of two reals in units of the spacing at a.
real ulps(real a, real b) { return std::abs(a - b) / (std::nextafter(std::abs(a), HUGE_VAL) - std::abs(a)); }

struct named_table { const char* name; sb::phase_table t; };
const std::vector<named_table>& tables() {
  static const std::vector<named_table> v{
      {"liquid", liquid_table()}, {"vapour", vapour_table()}, {"region3", region3_table()}};
  return v;
}

}  // namespace

STDG_TEST(solver_stops_on_exact_events) {
  // r(T) = T^3 - 2: the returned T is a floating-point neighbour of the root.
  int calls = 0;
  const auto cube = [&](real T) {
    ++calls;
    return sb::root_sample{true, T * T * T - 2, 3 * T * T};
  };
  for (const real T0 : {0.5, 1.0, 1.3, 40.0}) {
    calls = 0;
    const sb::root_result r = sb::solve_increasing(cube, T0, cube(T0));
    STDG_CHECK(r.found);
    STDG_CHECK(r.evaluations == calls - 1);
    STDG_CHECK(ulps(r.T, std::cbrt(2.0)) <= 2);
  }
  // A root that is a floating-point number is returned with r == 0.
  const auto lin = [](real T) { return sb::root_sample{true, 4 * (T - 0.75), 4}; };
  const sb::root_result r0 = sb::solve_increasing(lin, 3.0, lin(3.0));
  STDG_CHECK(r0.found && r0.T == 0.75 && r0.r == 0);
}

STDG_TEST(solver_noise_floor_terminates_with_enclosure) {
  // An increasing function evaluated with deterministic round-off-like noise that makes
  // it non-monotone at the scale of a few spacings: the solve still terminates, and the
  // result is enclosed by a sign change.
  const auto noisy = [](real T) {
    const real exact = 1e6 * (T - 500.123456789);
    const real noise = 3e-10 * std::sin(1e15 * T);
    return sb::root_sample{true, exact + noise, 1e6};
  };
  for (const real T0 : {300.0, 499.0, 500.2, 700.0}) {
    const sb::root_result r = sb::solve_increasing(noisy, T0, noisy(T0));
    STDG_CHECK(r.found);
    STDG_CHECK(std::abs(r.r) <= 3e-10 + 1e6 * 4 * eps * 500);
    STDG_CHECK(r.evaluations < 20);
  }
}

STDG_TEST(solver_failure_modes) {
  // No root inside the set where the function can be evaluated: the step is halved until
  // it vanishes; no number is returned.
  const auto edge = [](real T) { return sb::root_sample{T >= 1.0, T - 0.5, 1.0}; };
  const sb::root_result a = sb::solve_increasing(edge, 3.0, edge(3.0));
  STDG_CHECK(!a.found && std::isnan(a.T));
  // The root lies inside, but the Newton iterate leaves the set first: halving recovers.
  const auto inside = [](real T) { return sb::root_sample{T >= 1.0, std::log(T) - 0.5, 1 / T}; };
  const sb::root_result b = sb::solve_increasing(inside, 40.0, inside(40.0));
  STDG_CHECK(b.found && ulps(b.T, std::exp(0.5)) <= 2);
  // Non-increasing function without a bracket.
  const auto down = [](real T) { return sb::root_sample{true, 1 - T, -1.0}; };
  STDG_CHECK(!sb::solve_increasing(down, 3.0, down(3.0)).found);
  // A function with a local maximum between the start and nothing beyond: Newton steps do
  // not decrease |r| and no sign change exists; not reported as found.
  const auto hump = [](real T) { return sb::root_sample{true, -1 - (T - 2) * (T - 2), -2 * (T - 2)}; };
  STDG_CHECK(!sb::solve_increasing(hump, 1.0, hump(1.0)).found);
  // With a bracket, a non-positive derivative falls back to bisection.
  const auto flat = [](real T) { return sb::root_sample{true, T * T * T, 0.0}; };
  const sb::root_result c = sb::solve_increasing(flat, 1.0, flat(1.0), -2.0, 1.0);
  STDG_CHECK(c.found && std::abs(c.T) < 1e-100);
}

STDG_TEST(solver_returns_roots_on_non_monotone_functions) {
  // Review B1/B3 of PR #83: a Newton step that does not decrease |r| (an overshoot far from
  // the root, or a step across a region where r decreases) must not end the solve. r has a
  // local maximum at -1/sqrt(3) and a minimum at 1/sqrt(3); for every start and level the
  // result is a root to round-off, whichever of the roots is reached.
  for (const real level : {-0.5, -0.3, 0.0, 0.2, 0.38, 0.6}) {
    const auto f = [&](real T) { return sb::root_sample{true, T * T * T - T - level, 3 * T * T - 1}; };
    for (real T0 = -3.0; T0 <= 3.0; T0 += 0.0371) {
      const sb::root_sample s0 = f(T0);
      const sb::root_result r = sb::solve_increasing(f, T0, s0);
      if (!r.found) continue;  // e.g. a start on the decreasing part without a bracket
      STDG_CHECK(std::abs(r.r) <= 64 * eps);
      STDG_CHECK(std::abs(f(r.T).r) <= 64 * eps);
    }
  }
  // An increasing function far from its root: overshoots on both sides end in the root.
  const auto at = [](real T) { return sb::root_sample{true, std::atan(T - 0.3), 1 / (1 + (T - 0.3) * (T - 0.3))}; };
  for (const real T0 : {-1.5, 1.39, 2.0}) {
    const sb::root_result r = sb::solve_increasing(at, T0, at(T0));
    STDG_CHECK(!r.found || ulps(r.T, 0.3) <= 4);
  }
}

STDG_TEST(cold_start_is_stateless_and_exact) {
  for (const named_table& nt : tables()) {
    const sb::helmholtz_eos eos(nt.t);
    uniform rnd(7);
    real worst_defect = 0;
    std::array<int, 16> hist{};
    for (int k = 0; k < 3000; ++k) {
      const sb::patch& P = nt.t.patches[static_cast<std::size_t>(k) % nt.t.patches.size()];
      real rho = 0, T = 0;
      physical(P, rnd(-1, 1), rnd(-1, 1), rho, T);
      const sb::natural_state<real> n = eos.natural(rho, T);
      if (n.st == sb::status::invalid) continue;
      // A generic energy (not the exact image of a representable temperature).
      const real e = n.e + rnd(-1, 1) * 1e-9 * std::abs(n.f);
      const sb::state<real> a = eos.eval(rho, e);
      // Interleave an unrelated evaluation: no hidden state.
      (void)eos.eval(rho * 1.01, e * 0.99);
      const sb::state<real> b = eos.eval(rho, e);
      STDG_CHECK(a.st != sb::status::invalid);
      STDG_CHECK(same_bits(a.T, b.T) && same_bits(a.p, b.p) && same_bits(a.p_rhoe, b.p_rhoe));
      STDG_CHECK(a.inner_evaluations == b.inner_evaluations);
      worst_defect = std::max(worst_defect, std::abs(a.e_defect) / (std::abs(n.f) + std::abs(T * n.s)));
      ++hist[static_cast<std::size_t>(std::min(a.inner_evaluations, 15))];
    }
    std::printf("  %s: cold-start evaluations histogram (1..15+):", nt.name);
    for (std::size_t i = 1; i < hist.size(); ++i) std::printf(" %d", hist[i]);
    std::printf("; largest energy defect %.2e (relative to |f| + |T s|)\n", worst_defect);
    STDG_CHECK(worst_defect <= std::sqrt(eps));
  }
}

STDG_TEST(warm_start_history_dependence) {
  // The warm-started result depends on the start value through the point at which the
  // exact stopping conditions are met. Quantified here: the temperatures returned from
  // different starts differ by a few spacings of T, the energy defect stays at round-off,
  // and the outputs differ by the corresponding round-off. The stateless result is
  // reproduced bitwise only by chance.
  const std::array<real, 8> offsets{-10.0, -1.0, -1e-2, -1e-6, 1e-6, 1e-2, 1.0, 10.0};
  for (const named_table& nt : tables()) {
    const sb::helmholtz_eos eos(nt.t);
    uniform rnd(9);
    real worst_ulps = 0, worst_p = 0, worst_defect = 0, sum_ulps = 0;
    long count = 0, bitwise = 0;
    for (int k = 0; k < 1500; ++k) {
      const sb::patch& P = nt.t.patches[static_cast<std::size_t>(k) % nt.t.patches.size()];
      real rho = 0, T = 0;
      physical(P, rnd(-0.9, 0.9), rnd(-0.9, 0.9), rho, T);
      const sb::natural_state<real> n = eos.natural(rho, T);
      if (n.st == sb::status::invalid) continue;
      const real e = n.e + rnd(-1, 1) * 1e-9 * std::abs(n.f);
      const sb::state<real> cold = eos.eval(rho, e);
      for (const real dT : offsets) {
        const sb::state<real> warm = eos.eval(rho, e, T + dT);
        STDG_CHECK(warm.st != sb::status::invalid);
        if (warm.st == sb::status::invalid) continue;
        const real u = ulps(cold.T, warm.T);
        worst_ulps = std::max(worst_ulps, u);
        sum_ulps += u;
        worst_p = std::max(worst_p, std::abs(warm.p - cold.p) / (rho * cold.c2));
        worst_defect = std::max(worst_defect, std::abs(warm.e_defect) / (std::abs(n.f) + std::abs(T * n.s)));
        bitwise += same_bits(cold.T, warm.T);
        ++count;
      }
    }
    std::printf("  %s: %ld warm solves; T differs from the stateless result by at most %.0f spacings "
                "(mean %.2f), bitwise equal in %.1f %%; |dp|/(rho c2) <= %.1e; energy defect <= %.1e\n",
                nt.name, count, worst_ulps, sum_ulps / static_cast<real>(count),
                100.0 * static_cast<real>(bitwise) / static_cast<real>(count), worst_p, worst_defect);
    // Both are solutions to round-off; the numbers above are the quantification. Asserted
    // is agreement far inside half the working precision.
    STDG_CHECK(worst_defect <= std::sqrt(eps));
    STDG_CHECK(worst_ulps * eps <= std::sqrt(eps));
  }
}

STDG_TEST(warm_start_falls_back_to_cold_start) {
  // A start value that cannot be evaluated, or from which the solve fails, is replaced by
  // the stateless start: the result is then bitwise the stateless one.
  const sb::phase_table& t = tables()[1].t;
  const sb::helmholtz_eos eos(t);
  const sb::natural_state<real> n = eos.natural(3.0, 600.0);
  const sb::state<real> cold = eos.eval(3.0, n.e);
  for (const real T0 : {5.0, 5000.0, -3.0, std::nan("")}) {
    const sb::state<real> warm = eos.eval(3.0, n.e, T0);
    STDG_CHECK(warm.st == sb::status::in_table);
    STDG_CHECK(same_bits(warm.T, cold.T));
    STDG_CHECK(warm.inner_evaluations == cold.inner_evaluations + 1);
  }
}

STDG_TEST(batched_evaluation) {
  const sb::phase_table& t = tables()[1].t;
  const sb::helmholtz_eos eos(t);
  std::vector<real> rho{1.0, 3.0, 8.0, 3.0}, e(4), T{0, 0, 0, 0};
  for (std::size_t k = 0; k < 4; ++k) e[k] = eos.natural(rho[k], 560.0 + 20.0 * static_cast<real>(k)).e;
  e[3] = 1.0;  // no solution
  std::vector<sb::state<real>> a(4), b(4);
  eos.eval(rho, e, a);
  T = {555.0, 585.0, 601.0, 640.0};
  eos.eval(rho, e, T, b);
  const std::vector<real> T_before = T;
  for (std::size_t k = 0; k < 3; ++k) {
    STDG_CHECK(a[k].st == sb::status::in_table && b[k].st == sb::status::in_table);
    STDG_CHECK_CLOSE(a[k].T, 560.0 + 20.0 * static_cast<real>(k), 1e-9);
    STDG_CHECK_CLOSE(b[k].T, a[k].T, 1e-9);
  }
  STDG_CHECK(a[3].st == sb::status::invalid && b[3].st == sb::status::invalid);
  // The start values are input only: committing accepted temperatures is the caller's step.
  STDG_CHECK(T == T_before);
}

namespace {

/// Liquid test table with a fold in its temperature band: the low patch is fitted on
/// 300-385 K, so the band 385-395 K lies in its u-extension (states there are `extended`),
/// and a constant B is added to the high patch. In the band the blend then carries
/// -T W''(T) B in c_v, which is negative where W'' > 0 for B large enough: e_B(rho, .) has
/// a local maximum and minimum, and e_B = e three solutions for e between them.
const sb::phase_table& fold_table() {
  static const sb::phase_table t = [] {
    sb::phase_table x;
    x.patches = {liquid_patch(300, 385, 13), liquid_patch(380, 480, 13)};
    x.patches[1].c[0] += 300.0;  // J/kg, c_00 multiplies T_0(X) T_0(u) = 1
    x.blend = sb::blend_coordinate::temperature;
    x.bands = {{385, 395}};
    x.tol = t3_tolerances();
    return x;
  }();
  return t;
}

}  // namespace

STDG_TEST(non_unique_temperature_is_invalid_from_every_start) {
  // Review B3 of PR #83 on a table built for it. For densities across the band, e_B(rho, .)
  // is scanned densely on the band; at energies with more than one solution the evaluation
  // is invalid with the stability indicator whatever the start, elsewhere every start gives
  // the one solution.
  const sb::phase_table& t = fold_table();
  const sb::helmholtz_eos eos(t);
  const sb::band bd = t.bands[0];
  long multi = 0, single = 0, wrong = 0, folded_states = 0;
  real worst = 0;
  const real q_lo = std::log(if97::evaluate_pT(if97::Equation::region1, 18e6, 390.0).value().props.rho);
  const real q_hi = std::log(if97::evaluate_pT(if97::Equation::region1, 5e6, 390.0).value().props.rho);
  for (int i = 0; i <= 8; ++i) {
    const real rho = std::exp(q_lo + (q_hi - q_lo) * i / 8.0);
    std::vector<real> Ts, es;
    for (real T = bd.lo; T <= bd.hi; T += 0.0005) {
      const sb::root_sample x = eos.energy_sample(rho, T, 0.0);
      if (!x.valid) continue;
      Ts.push_back(T);
      es.push_back(x.r);
      if (x.dr <= 0) ++folded_states;
    }
    STDG_CHECK(Ts.size() > 2);
    std::vector<real> extrema;
    for (std::size_t k = 1; k + 1 < es.size(); ++k)
      if ((es[k] - es[k - 1]) * (es[k + 1] - es[k]) < 0) extrema.push_back(es[k]);
    for (int j = 1; j < 300; ++j) {
      const real e = es.front() + (es.back() - es.front()) * j / 300.0;
      bool near = false;
      for (const real x : extrema) near = near || std::abs(e - x) <= 1e-9 * std::abs(x);
      if (near) continue;
      int roots = 0;
      real T_root = 0;
      for (std::size_t k = 1; k < es.size(); ++k)
        if ((es[k - 1] - e) * (es[k] - e) <= 0 && es[k] != e) {
          ++roots;
          T_root = Ts[k];
        }
      const sb::state<real> cold = eos.eval(rho, e);
      (roots >= 2 ? multi : single) += 1;
      const bool ok = roots >= 2 ? (cold.st == sb::status::invalid && cold.stability_lost)
                                 : (cold.st == sb::status::extended && std::abs(cold.T - T_root) <= 1e-3);
      wrong += !ok;
      for (const real T0 : {bd.lo - 3, bd.lo + 2, 390.0, bd.hi - 2, bd.hi + 3}) {
        const sb::state<real> warm = eos.eval(rho, e, T0);
        wrong += warm.st != cold.st;
        if (warm.st != sb::status::invalid && cold.st != sb::status::invalid)
          worst = std::max(worst, ulps(cold.T, warm.T));
      }
    }
  }
  std::printf("  %ld band states with c_v <= 0; %ld energies with several solutions, %ld with one; %ld wrong; "
              "warm T within %.0f spacings of the stateless one\n",
              folded_states, multi, single, wrong, worst);
  STDG_CHECK(folded_states > 0 && multi > 0 && single > 0);
  STDG_CHECK(wrong == 0);
  STDG_CHECK(worst <= 1e4);
}

STDG_TEST(non_concave_natural_state_is_reported_not_invalid) {
  // ADR 0019: c_v <= 0 at a state that is not invalid is the reported stability indicator.
  const sb::phase_table& t = fold_table();
  const sb::helmholtz_eos eos(t);
  const real rho = if97::evaluate_pT(if97::Equation::region1, 10e6, 390.0).value().props.rho;
  long reported = 0;
  for (real T = 385.0; T <= 395.0; T += 0.01) {
    const sb::natural_state<real> n = eos.natural(rho, T);
    if (n.st == sb::status::invalid) continue;
    STDG_CHECK(n.st == sb::status::extended && n.c2 > 0);
    STDG_CHECK(n.stability_lost == !(n.cv > 0 && n.p_rho > 0));
    reported += n.stability_lost;
  }
  STDG_CHECK(reported > 0);
}

STDG_TEST(warm_adapter_commits_only_accepted_states) {
  // Review B3 of PR #83: F(u) of the warm adapter must not depend on the trials evaluated
  // before. Two trial sequences between the same commits give bitwise the same pressure.
  const sb::phase_table& t = fold_table();
  const sb::helmholtz_eos eos(t);
  const real rho = if97::evaluate_pT(if97::Equation::region1, 10e6, 390.0).value().props.rho;
  const real e0 = eos.natural(rho, 383.0).e, e1 = eos.natural(rho, 400.0).e;
  sb::euler_eos_warm a(eos), b(eos);
  STDG_CHECK(a.commit(rho, e0) && b.commit(rho, e0));
  (void)a.pressure(rho, e1);
  for (real e = e0; e < e1; e += (e1 - e0) / 7) (void)b.pressure(rho, e);
  const real ea = e0 + 0.37 * (e1 - e0);
  STDG_CHECK(a.pressure(rho, ea).p == b.pressure(rho, ea).p);
  STDG_CHECK(a.committed_temperature() == b.committed_temperature());
  // The committed temperature is that of the committed state.
  STDG_CHECK(std::abs(a.committed_temperature() - 383.0) <= 1e-6);
}

int main() { return stdg::test::run_all(); }
