// Point kinetics with KINSOL (default tolerances): step and ramp reactivity against
// independent references, slab-end order 2N+1, prompt jump, positivity, step guard
// (T4 sections 5.2-5.6, 7). WP L2b-PK (#57).
#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>

#include "pke_common.hpp"
#include "stdg/kinetics/poison_data.hpp"
#include "test_util.hpp"

using namespace pke;

namespace {

ref::Vec expm_apply(const KineticsModel& m, ref::ld rho, ref::ld T, const std::vector<real>& y0) {
  const std::size_t n = y0.size();
  const ref::Mat E = ref::expm(pke_matrix(m.dn, rho), n, T);
  ref::Vec y(n, 0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) y[i] += E[i * n + j] * y0[j];
  return y;
}

template <std::size_t N>
void step_orders(const KineticsModel& m, real rho, real T, std::initializer_list<int> Ks, double min_err) {
  const auto y0 = m.steady_state(1.0);
  const ref::Vec ex = expm_apply(m, rho, T, y0);
  std::vector<double> en, ed;
  for (const int K : Ks) {
    const auto y = march_uniform<N>(m, [rho](real) { return rho; }, y0, T, K);
    STDG_CHECK(!y.empty());
    if (y.empty()) return;
    en.push_back(static_cast<double>(std::abs(y[0] - ex[0]) / std::abs(ex[0])));
    ed.push_back(static_cast<double>(std::abs(y[1] - ex[1]) / std::abs(ex[1])));
  }
  std::printf("  step N=%zu rho=%g:", N, rho);
  for (std::size_t k = 0; k < en.size(); ++k) std::printf(" n %.2e d1 %.2e |", en[k], ed[k]);
  std::printf("\n   rates n:");
  for (std::size_t k = 1; k < en.size(); ++k) std::printf(" %.2f", rate(en[k - 1], en[k]));
  std::printf("\n");
  // asymptotic rate 2N+1 on every pair above round-off
  for (std::size_t k = 1; k < en.size(); ++k)
    if (en[k] > min_err) STDG_CHECK(rate(en[k - 1], en[k]) > 2.0 * N + 1 - 0.25);
}

}  // namespace

// Linear step: the reference is the long-double matrix exponential. For constant coefficients
// DG(N) is the (N, N+1) Pade approximant (T4 Prop. 5.2), so the slab-end order is 2N+1.
STDG_TEST(step_reactivity_order_2N_plus_1) {
  KineticsModel m;
  m.dn = keepin(1e-3);  // prompt mode resolved by the slabs: asymptotic regime
  step_orders<1>(m, 0.003, 1.0, {4, 8, 16, 32, 64}, 1e-13);
  step_orders<2>(m, 0.003, 1.0, {4, 8, 16, 32}, 1e-13);
  step_orders<3>(m, 0.003, 1.0, {2, 4, 8, 16}, 1e-13);
}

// Realistic Lambda = 2e-5 s: step to rho = beta/2 against the matrix exponential, including the
// prompt jump (T4 Prop. 5.6): n(0+) -> beta/(beta - rho) = 2 in the limit Lambda -> 0.
STDG_TEST(step_reactivity_realistic_lambda) {
  KineticsModel m;
  m.dn = keepin(2e-5);
  const real beta = m.dn.beta_total(), rho = 0.5 * beta;
  const auto y0 = m.steady_state(1.0);
  for (const real T : {0.05, 1.0, 10.0}) {
    const ref::Vec ex = expm_apply(m, rho, T, y0);
    const auto y = march_uniform<3>(m, [rho](real) { return rho; }, y0, T, static_cast<int>(std::ceil(T / 2.5e-4)));
    STDG_CHECK(!y.empty());
    const double e = static_cast<double>(std::abs(y[0] - ex[0]) / ex[0]);
    std::printf("  rho = beta/2, N=3, h=2.5e-4: T=%g n=%.10f exact=%.10Lf rel.err %.2e\n", T, y[0], ex[0], e);
    STDG_CHECK(e < 1e-9);
  }
  // prompt jump: after a few prompt periods n ~ 2 (plus slow delayed growth)
  const ref::Vec ex = expm_apply(m, rho, 0.05, y0);  // 8 prompt periods Lambda/(beta - rho)
  STDG_CHECK(std::abs(ex[0] - 2.0) < 0.05);
}

// Linear ramp rho = 0.004 t (T4 5.4 table, Lambda = 2e-5 s, T = 0.8 s). The reference is a 4-stage
// Gauss-Legendre IRK in long double. The slab-end errors of u(1^-) reproduce the T4 table
// computed by the independent Python prototype (docs/theory/checks/t4_galerkin.py).
STDG_TEST(ramp_reactivity_vs_gauss_irk_and_T4_table) {
  KineticsModel m;
  m.dn = keepin(2e-5);
  const auto y0 = m.steady_state(1.0);
  const real T = 0.8;
  const ref::GaussIRK irk(4);
  const auto& dn = m.dn;
  auto f = [&](ref::ld t, const ref::Vec& y) {
    ref::Mat A = pke_matrix(dn, 0.004L * t);
    ref::Vec r(7, 0);
    for (std::size_t i = 0; i < 7; ++i)
      for (std::size_t j = 0; j < 7; ++j) r[i] += A[i * 7 + j] * y[j];
    return r;
  };
  auto jac = [&](ref::ld t, const ref::Vec&) { return pke_matrix(dn, 0.004L * t); };
  ref::Vec ye(y0.begin(), y0.end());
  const int steps = 16000;
  for (int k = 0; k < steps; ++k) ye = irk.step(f, jac, T * k / steps, ye, T / steps);
  // T4 table (slab-end u(1^-) relative error of n): {4, 16, 64} slabs
  const double t4[3][3] = {{8.0e-3, 4.0e-4, 1.1e-5}, {5.6e-4, 5.5e-6, 1.3e-8}, {3.0e-5, 4.7e-8, 9.5e-12}};
  auto run = [&](auto tag, int row) {
    constexpr std::size_t N = decltype(tag)::value;
    int c = 0;
    std::printf("  ramp N=%zu:", N);
    for (const int K : {4, 16, 64}) {
      const auto y = march_uniform<N>(m, [](real t) { return 0.004 * t; }, y0, T, K);
      STDG_CHECK(!y.empty());
      if (y.empty()) return;
      const double e = static_cast<double>(std::abs(y[0] - ye[0]) / ye[0]);
      const double ed = static_cast<double>(std::abs(y[1] - ye[1]) / ye[1]);
      std::printf(" K=%d n %.2e (T4 %.1e) d1 %.2e |", K, e, t4[row][c], ed);
      // agreement with the T4 prototype to its two printed digits
      STDG_CHECK(std::abs(e - t4[row][c]) <= 0.06 * t4[row][c] + 2e-13);
      // the precursors stay several orders more accurate than n (T4 Obs. 5.5a)
      STDG_CHECK(ed < 1e-2 * e);
      ++c;
    }
    std::printf("\n");
  };
  run(std::integral_constant<std::size_t, 1>{}, 0);
  run(std::integral_constant<std::size_t, 2>{}, 1);
  run(std::integral_constant<std::size_t, 3>{}, 2);
}

// T4 5.6: no negative n for a scram of rho = -5 beta for any h (N <= 3), single slab from
// equilibrium. A deep scram (-15 beta, N = 1, h = 1.5 ms) gives a negative slab-end n when the
// slab is accepted as solved (sign halving off; flagged by the Bernstein report). With the
// default options the march halves the slab on the exact sign test (B1 of the #115 review) and
// n stays positive.
STDG_TEST(positivity_scram) {
  KineticsModel m;
  m.dn = keepin(2e-5);
  const real beta = m.dn.beta_total();
  const auto y0 = m.steady_state(1.0);
  auto scan = [&](auto tag) {
    constexpr std::size_t N = decltype(tag)::value;
    for (const real h : {1e-5, 1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 0.1, 1.0}) {
      const auto y = march_uniform<N>(m, [beta](real) { return -5 * beta; }, y0, h, 1);
      STDG_CHECK(!y.empty() && y[0] > 0);
      for (std::size_t i = 1; i < y.size(); ++i) STDG_CHECK(y[i] > 0);
    }
  };
  scan(std::integral_constant<std::size_t, 1>{});
  scan(std::integral_constant<std::size_t, 2>{});
  scan(std::integral_constant<std::size_t, 3>{});

  const real rho = -15 * beta, h = 1.5e-3;
  const ref::Vec ex = expm_apply(m, rho, h, y0);
  std::vector<SlabRecord> rec;
  // Unprotected DG(1) slab: negative slab-end n (R_1(z) < 0 for z < -3).
  const auto y1 = march_uniform<1>(m, [rho](real) { return rho; }, y0, h, 1, true, &rec, {}, false);
  std::printf("  N=1 rho=-15 beta h=1.5 ms, no halving: n_end %.4e (exact %.4Le), Bernstein ratio %.3e\n",
              y1[0], ex[0], rec.back().bernstein_ratio);
  STDG_CHECK(y1[0] < 0);
  STDG_CHECK(rec.back().bernstein_ratio < 0 && rec.back().bernstein_var == 0);
  const auto y4 = march_uniform<1>(m, [rho](real) { return rho; }, y0, h, 4, true, &rec, {}, false);
  std::printf("  four sub-slabs: n_end %.4e\n", y4[0]);
  STDG_CHECK(y4[0] > 0);
  STDG_CHECK(std::abs(y4[0] - static_cast<double>(ex[0])) < 0.1 * static_cast<double>(ex[0]));
}

// Regression for B1 of the #115 review: with the default options (guard on, sign halving on)
// a -15 beta scram at N = 1 and h = 1.5 ms must give n > 0 at the slab end. The slab is halved
// on the exact sign test until every slab-end n, d_i is non-negative.
STDG_TEST(default_march_scram_minus_15_beta_stays_positive) {
  KineticsModel m;
  m.dn = keepin(2e-5);
  const real beta = m.dn.beta_total();
  const auto y0 = m.steady_state(1.0);
  const real rho = -15 * beta, h = 1.5e-3;
  const ref::Vec ex = expm_apply(m, rho, h, y0);
  std::vector<SlabRecord> rec;
  const auto y = march_uniform<1>(m, [rho](real) { return rho; }, y0, h, 1, true, &rec);
  STDG_CHECK(!y.empty());
  if (y.empty()) return;
  int deepest = 0;
  real hsum = 0;
  for (const auto& r : rec) {
    deepest = std::max(deepest, r.halvings);
    hsum += r.h;
    for (std::size_t v = 0; v < y0.size(); ++v) STDG_CHECK(r.y_end[v] >= 0);
  }
  std::printf("  default march: %zu slabs (deepest halving %d), n_end %.4e (exact %.4Le, rel. err %.2e)\n",
              rec.size(), deepest, y[0], ex[0], std::abs(y[0] - static_cast<double>(ex[0])) / static_cast<double>(ex[0]));
  STDG_CHECK(y[0] > 0);
  STDG_CHECK(deepest >= 1 && deepest <= PointKineticsMarch<1>::kMaxHalvings);
  STDG_CHECK(std::abs(hsum - h) <= 4 * std::numeric_limits<real>::epsilon() * h);
  // Accuracy at the resulting slab size: within 10 % as with four uniform sub-slabs above.
  STDG_CHECK(std::abs(y[0] - static_cast<double>(ex[0])) < 0.1 * static_cast<double>(ex[0]));
}

// T4 5.3 step guard: supercritical step, N = 2, requested slab of 60 s. Without the guard
// h omega_0 > p_2 and the slab-end value flips sign. With the guard the slab is split so that
// h omega <= p_2/2, and the result is positive and accurate.
STDG_TEST(step_guard_supercritical) {
  KineticsModel m;
  m.dn = keepin(2e-5);
  const real rho = 0.003;  // ~460 pcm
  const auto y0 = m.steady_state(1.0);
  std::size_t dim = 0;
  const auto A = core_linearisation(m, y0, rho, dim);
  const real om = growth_rate(A, dim).omega_real;
  const real T = 60;
  std::printf("  omega_0 = %.5f 1/s, h omega = %.2f, p_2 = %.4f\n", om, T * om, pade_real_pole(2));
  STDG_CHECK(T * om > pade_real_pole(2));
  // Unguarded and without the sign halving: the raw DG(2) slab.
  const auto ybad = march_uniform<2>(m, [rho](real) { return rho; }, y0, T, 1, false, nullptr, {}, false);
  STDG_CHECK(!ybad.empty() && ybad[0] < 0);
  std::vector<SlabRecord> rec;
  const auto y = march_uniform<2>(m, [rho](real) { return rho; }, y0, T, 1, true, &rec);
  const ref::Vec ex = expm_apply(m, rho, T, y0);
  std::printf("  guarded: %zu sub-slabs, n_end %.6e exact %.6Le\n", rec.size(), y[0], ex[0]);
  const std::size_t expect = static_cast<std::size_t>(std::ceil(T * om / step_guard_limit<2>()));
  STDG_CHECK(rec.size() == expect);
  for (const auto& r : rec) STDG_CHECK(r.h * om <= step_guard_limit<2>() * (1 + 1e-12));
  STDG_CHECK(y[0] > 0);
  // The guard bounds sign and stability, not accuracy: at h omega = p_2/2 the per-slab error of
  // R_2 is 8e-3 (T4 5.3), so five slabs give a few per cent.
  STDG_CHECK(std::abs(y[0] - static_cast<double>(ex[0])) < 0.05 * static_cast<double>(ex[0]));
}

// Prompt-jump limit Lambda = 0 (T4 Prop. 5.7): the DAE slab solve is regular and the result is
// the Lambda -> 0 limit of the Lambda > 0 solutions (difference O(Lambda)).
STDG_TEST(prompt_jump_limit) {
  KineticsModel m0;
  m0.dn = keepin(0.0);
  const real beta = m0.dn.beta_total(), rho = 0.5 * beta;
  const auto y0 = m0.steady_state(1.0);
  const auto ya = march_uniform<2>(m0, [rho](real) { return rho; }, y0, 0.1, 1);
  STDG_CHECK(!ya.empty());
  std::vector<double> d;
  for (const real L : {1e-7, 1e-8, 1e-9}) {
    KineticsModel m = m0;
    m.dn.Lambda = L;
    const auto y = march_uniform<2>(m, [rho](real) { return rho; }, y0, 0.1, 1);
    d.push_back(std::abs(y[0] - ya[0]) / ya[0]);
  }
  std::printf("  |n(Lambda) - n(0)|/n: %.2e %.2e %.2e; n(0) = %.6f\n", d[0], d[1], d[2], ya[0]);
  STDG_CHECK(d[1] < d[0] / 5 && d[2] < d[1] / 5);
  // quasi-static level: n ~ beta/(beta - rho) = 2 right after the jump (slow growth on top)
  STDG_CHECK(ya[0] > 2.0 && ya[0] < 2.1);
}

// D17 scaling with default KINSOL tolerances (WB-1 analogue): a slab at an exact steady state
// (full model: poisons and decay heat at equilibrium, critical rho_ext) is accepted at
// iteration 0, while a slab with a small reactivity step (1e-6) is iterated.
STDG_TEST(d17_steady_slab_accepted_at_initial_guess) {
  const DecayHeatData d = load_decay_heat(std::string(STDG_SOURCE_DIR) + "/data/decay_heat/endfb80_U235_thermal.txt");
  KineticsModel m;
  m.dn = keepin(2e-5);
  m.poisons = PoisonData::endfb80_u235(5e13, endfb80::sigma_c_2200_Xe135, endfb80::sigma_c_2200_Sm149);
  DecayHeatOptions o;
  o.P0 = 1e9;
  o.fission_fractions = {{"U235", 1.0}};
  m.decay_heat = make_decay_heat_model(d, o);
  const auto y0 = m.steady_state(1.0);
  const real rc = m.critical_rho_ext(y0);
  for (const real drho : {0.0, 1e-6}) {
    std::vector<SlabRecord> rec;
    const auto y = march_uniform<2>(m, [rc, drho](real) { return rc + drho; }, y0, 10.0, 5, true, &rec);
    STDG_CHECK(!y.empty());
    long it = 0;
    for (const auto& r : rec) it += static_cast<long>(r.newton);
    std::printf("  drho = %.0e: Newton iterations over 5 slabs: %ld, n(10 s) - 1 = %.3e\n", static_cast<double>(drho), it,
                static_cast<double>(y[0] - 1));
    if (drho == 0) {
      STDG_CHECK(it == 0);
    } else {
      for (const auto& r : rec) STDG_CHECK(r.newton >= 1);
    }
  }
}

// Hand-over from a prescribed phase to a solved phase (D39, ADR 0039 section 2). In a prescribed
// cooling phase (n held at 1e-3 of full power, T4 Prop. 4.1(3)) no row reads the precursors, so by default they are not
// enforced. At odd N a long slab ends with a negative precursor (R_1(z) < 0 for z < -3, here
// lambda_6 h = 30). A solved phase that starts from it is an input error (D19): refused, with no
// halving and no clipping. The same history is admissible with the opt-in switch (the slab is
// halved until the fastest group is resolved) and with N = 2 (no real zero of the numerator).
namespace {
struct handover_result {
  bool presc_ok = false, solved_ok = false;
  FailureKind kind = FailureKind::none;
  std::string failure;
  int neg_groups = 0, deepest_halving = 0, presc_slabs = 0;
  real most_negative = 0, t_after = 0;
  std::vector<real> y_start, y_end;
  real solved_h = 0;
};

template <std::size_t N>
handover_result cool_then_solve(const KineticsModel& m, bool enforce_precursors, real T_cool, real h_solved) {
  handover_result out;
  solver::Context ctx;
  KineticsSlab<N> s(m, [](real) { return 0.0; });
  s.set_prescribed_amplitude([](real) { return 1e-3; });  // held at 1e-3 of the full-power level
  MarchOptions o;
  o.enforce_precursors_prescribed = enforce_precursors;
  PointKineticsMarch<N> mar(ctx, std::move(s), o);
  mar.set_state(0, m.steady_state(1.0));
  out.presc_ok = mar.advance(T_cool);
  if (!out.presc_ok) {
    out.failure = mar.last_failure();
    return out;
  }
  for (const auto& r : mar.records()) {
    out.neg_groups = std::max(out.neg_groups, r.precursors_negative);
    out.most_negative = std::min(out.most_negative, r.precursor_most_negative);
    out.deepest_halving = std::max(out.deepest_halving, r.halvings);
  }
  out.presc_slabs = static_cast<int>(mar.records().size());
  out.y_start = mar.state();
  mar.slab().set_prescribed_amplitude({});  // hand over to the solved phase at a slab boundary
  out.solved_h = h_solved;
  const real t_before = mar.time();
  out.solved_ok = mar.advance(h_solved);
  out.kind = mar.last_failure_kind();
  out.failure = mar.last_failure();
  out.t_after = mar.time() - t_before;
  out.y_end = mar.state();
  return out;
}
}  // namespace

STDG_TEST(handover_carry_over_of_negative_precursor_is_refused) {
  KineticsModel m;
  m.dn = keepin(1e-3);  // prompt mode resolved by the solved slab
  const real T_cool = 10.0, h = 0.05;
  const auto r = cool_then_solve<1>(m, false, T_cool, h);
  std::printf("  N=1 prescribed cooling, one slab of %g s: %d precursor groups negative at the slab end, most negative "
              "%.3e of its D17 magnitude\n", T_cool, r.neg_groups, r.most_negative);
  std::printf("  solved phase: %s\n", r.failure.c_str());
  STDG_CHECK(r.presc_ok);  // the prescribed phase is accepted: no row reads the precursors
  STDG_CHECK(r.neg_groups >= 1 && r.most_negative < 0);
  STDG_CHECK(!r.solved_ok);
  STDG_CHECK(r.kind == FailureKind::negative_start_state);
  STDG_CHECK(r.failure.find("input error (D19)") != std::string::npos);
  STDG_CHECK(r.failure.find("precursor d_") != std::string::npos);
  STDG_CHECK(r.t_after == 0);        // no slab was taken: no halving
  STDG_CHECK(r.y_end == r.y_start);  // and nothing was clipped or repaired
}

STDG_TEST(handover_same_history_admissible_with_switch_or_even_degree) {
  KineticsModel m;
  m.dn = keepin(1e-3);  // prompt mode resolved by the solved slab
  const real T_cool = 10.0, h = 0.05;
  auto reference_error = [&](const handover_result& r) {
    const ref::Vec ex = expm_apply(m, 0.0, h, r.y_start);
    real worst = 0;
    for (std::size_t i = 0; i < r.y_end.size(); ++i)
      worst = std::max(worst, static_cast<real>(std::abs(r.y_end[i] - ex[i]) / std::abs(ex[i])));
    return worst;
  };
  // N = 1 with the switch on: the cooling slab is halved until the fastest group is resolved.
  const auto a = cool_then_solve<1>(m, true, T_cool, h);
  if (!a.solved_ok) std::printf("  N=1 switch on, solved phase failed: %s\n", a.failure.c_str());
  std::printf("  N=1 switch on: %d prescribed slabs (deepest halving %d), solved phase vs matrix exponential %.2e\n",
              a.presc_slabs, a.deepest_halving, a.solved_ok ? reference_error(a) : -1.0);
  STDG_CHECK(a.presc_ok && a.solved_ok);
  STDG_CHECK(a.deepest_halving >= 1 && a.deepest_halving <= PointKineticsMarch<1>::kMaxHalvings);
  STDG_CHECK(a.neg_groups == 0);
  for (std::size_t v = 0; v < a.y_start.size(); ++v) STDG_CHECK(a.y_start[v] >= 0);
  if (a.solved_ok) STDG_CHECK(reference_error(a) < 1e-2);
  // N = 2, default options: the numerator of R_2 has no real zero, nothing negative.
  const auto b = cool_then_solve<2>(m, false, T_cool, h);
  if (!b.solved_ok) std::printf("  N=2 default, solved phase failed: %s\n", b.failure.c_str());
  std::printf("  N=2 default: %d prescribed slab(s), negative precursor groups %d, solved phase vs matrix exponential %.2e\n",
              b.presc_slabs, b.neg_groups, b.solved_ok ? reference_error(b) : -1.0);
  STDG_CHECK(b.presc_ok && b.solved_ok);
  STDG_CHECK(b.neg_groups == 0 && b.presc_slabs == 1);
  for (std::size_t v = 0; v < b.y_start.size(); ++v) STDG_CHECK(b.y_start[v] >= 0);
  if (b.solved_ok) STDG_CHECK(reference_error(b) < 1e-5);
}

STDG_TEST(handover_negative_set_state_is_refused) {
  KineticsModel m;
  m.dn = keepin(2e-5);
  for (const index_t v : {index_t(0), index_t(2)}) {  // n, then precursor d_2
    solver::Context ctx;
    KineticsSlab<2> s(m, [](real) { return 0.0; });
    PointKineticsMarch<2> mar(ctx, std::move(s));
    auto y = m.steady_state(1.0);
    y[static_cast<std::size_t>(v)] = -1e-3;
    mar.set_state(0, y);
    STDG_CHECK(!mar.advance(0.1));
    STDG_CHECK(mar.last_failure_kind() == FailureKind::negative_start_state);
    std::printf("  set_state with a negative value: %s\n", mar.last_failure().c_str());
    STDG_CHECK(mar.last_failure().find(v == 0 ? "n =" : "precursor d_2") != std::string::npos);
    STDG_CHECK(mar.time() == 0 && mar.state() == y && mar.records().empty());
  }
}

int main() { return stdg::test::run_all(); }
