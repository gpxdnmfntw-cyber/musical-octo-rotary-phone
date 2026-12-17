// Closed loop with a pump, a heater, a cooler and a calibrated form loss (WP-SS, issue #88):
// continuation from rest with the three candidates of D26 at two resolutions, balances of the
// certified state, calibration recovering a known K, an unsolvable calibration, the null
// transient, the rank check of T8 R9, and the evidence file of WP-ACC.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "cases.hpp"
#include "rank_checks.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::steady_test;

namespace {

constexpr std::size_t N = 3;
// D45: a wrapper run that reaches PtcOptions::max_steps is repeated once with the cap lifted.
// The lifted runs take tens of minutes (docs/steady.md section 3), so they run only when
// STDG_STEADY_LIFTED_CAP gives the lifted cap (the table in docs/steady.md used 20000).
long lifted_max_steps() {
  const char* v = std::getenv("STDG_STEADY_LIFTED_CAP");
  return v ? std::atol(v) : 0;
}
solver::Context& ctx() {
  static solver::Context c;
  return c;
}

steady::ContinuationOptions candidate(int which) {
  steady::ContinuationOptions o;
  if (which == 2) {
    o.method = steady::Continuation::algorithm_4_8;
  } else {
    o.method = steady::Continuation::wrapper;
    o.ptc.inner_iterations = which == 0 ? 1 : 5;
  }
  return o;
}
const char* candidate_name(int which) {
  return which == 0 ? "wrapper, inner 1" : (which == 1 ? "wrapper, inner 5" : "T8 Alg. 4.8");
}

/// Certified loop state at theta (from rest, Algorithm 4.8).
struct Solved {
  Loop<N> loop;
  std::vector<real> w;
  std::vector<real> lambda;
  steady::ContinuationReport rep;
  explicit Solved(std::size_t K, real theta = 1.0, real pump = 1.74, bool form_loss = true)
      : loop(K, pump, form_loss), w(loop.start()) {
    steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(w)}, {loop.parameter(theta)});
    rep = drv.continuation(w, candidate(2));
    lambda.assign(drv.multipliers().begin(), drv.multipliers().end());
    loop.sys->load(w);
  }
};

real face_mass_flow(const Loop<N>& loop, std::span<const real> w, index_t j) {
  return steady::face_flux(*loop.slab, w, j).flux[0];
}

/// Clenshaw-Curtis weights of the padded grid of the slab (the quadrature of Pi_N I_M S).
template <std::size_t M>
std::array<real, M + 1> cc_weights() {
  std::array<real, M + 1> r{};
  const auto& W = cheb::values_to_coeffs_matrix<M>();
  constexpr auto I = cheb::integral_weights<M + 1>();
  for (std::size_t k = 0; k <= M; ++k)
    for (std::size_t n = 0; n <= M; ++n) r[k] += W(n, k) * I[n];
  return r;
}

void print_pivots(const char* what, const steady::PivotReport& p) {
  if (!p.available) {
    std::printf("       %s: no factorization\n", what);
    return;
  }
  if (p.shifted)
    std::printf("       %s (shift diag(T/U)/dtau, dtau %.3e): relative smallest pivot per pipe", what, p.dtau);
  else
    std::printf("       %s (unshifted): relative smallest pivot per pipe", what);
  for (const real v : p.pipe_min_pivot) std::printf(" %.3e", v);
  std::printf(", Schur complement (%td x %td) %.3e%s\n", p.schur_size, p.schur_size, p.schur_min_pivot,
              p.failed_pipe >= 0 || p.schur_failed ? " FAILED" : "");
}

void print_row(const char* name, std::size_t K, const steady::ContinuationReport& rep) {
  std::printf("  %-17s %3zu   %-14s %6ld  %8ld  %6ld  %9ld  %6ld  %10ld  %.3e (bound %.3e)\n", name, K,
              steady::to_string(rep.status), rep.pseudo_steps, rep.rejected_steps, rep.counts.newton,
              rep.counts.residuals, rep.counts.krylov, rep.certificate.calls,
              rep.certificate.lambda.empty() ? 0.0 : rep.certificate.lambda[0],
              rep.certificate.lambda_bound.empty() ? 0.0 : rep.certificate.lambda_bound[0]);
  std::printf("      final dtau %.3e; %s | certificate: %s, max_scaled_residual %.3e\n", rep.final_dtau,
              rep.message.c_str(), rep.certificate.message.c_str(), rep.certificate.max_scaled_residual);
  print_pivots("continuation, last factorization", rep.pivots);
  print_pivots("certificate, last factorization", rep.certificate.pivots);
  std::fflush(stdout);
}

}  // namespace

STDG_TEST(loop_from_rest_candidates) {
  std::printf("  candidate          K   status          pseudo  rejected  newton  residuals  krylov  cert.calls  lambda\n");
  for (const std::size_t K : {10u, 20u}) {
    for (int which = 0; which < 3; ++which) {
      Loop<N> loop(K);
      std::vector<real> w = loop.start();
      steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(w)}, {loop.parameter(1.0)});
      auto opt = candidate(which);
      auto rep = drv.continuation(w, opt);
      print_row(candidate_name(which), K, rep);
      // D45: a wrapper run that ends at max_steps is repeated once with the cap lifted.
      if (which < 2 && rep.message.rfind("max_steps reached", 0) == 0) {
        if (lifted_max_steps() > 0) {
          w = loop.start();
          steady::SteadyDriver d2(ctx(), *loop.sys, {loop.border(w)}, {loop.parameter(1.0)});
          opt.ptc.max_steps = lifted_max_steps();
          rep = d2.continuation(w, opt);
          print_row("  cap lifted", K, rep);
        } else {
          std::printf("      (cap-lifted repetition of D45: set STDG_STEADY_LIFTED_CAP)\n");
        }
      }
      // D24/D26: the wrapper form is reported, not asserted (path parameters); Algorithm 4.8
      // is the candidate that certifies the loop from rest.
      if (which == 2) {
        STDG_CHECK(rep.status == steady::Status::certified);
        STDG_CHECK(rep.certificate.status == steady::Status::certified);
      }
    }
  }
}

// Balances of the certified state (issue #88 acceptance 1). Per element, the T_0 rows of the
// steady residual integrate to Fhat(right) - Fhat(left) - (ds/2) CC(S) (T1 (3.4) with
// Legendre-test lifting), so around the loop the face fluxes telescope and every balance
// closes to sum_i omega_i (|G_i| + gamma_n T_i): the round-off bound of the certified rows.
STDG_TEST(loop_balances_close) {
  for (const std::size_t K : {10u, 20u}) {
    Solved s(K);
    STDG_CHECK(s.rep.certificate.status == steady::Status::certified);
    auto& loop = s.loop;
    steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(s.w)}, {loop.parameter(1.0)});
    drv.set_multipliers(s.lambda);
    const auto T = drv.row_magnitudes(s.w);
    const real g = drv.rounding_bound();
    std::vector<real> G(s.w.size());
    const std::vector<real> th{1.0};
    loop.sys->residual(s.w, th, G);
    const auto& om = cheb::integral_weights<N + 1>();
    constexpr std::size_t n1 = N + 1, Mx = 2 * N + 1;
    const auto cc = cc_weights<Mx>();
    const auto& xg = cheb::cgl_nodes<Mx>();
    // mass: uniform face flux; element balance per face to the bound
    for (std::size_t c : {0u, 1u, 2u}) {
      real src = 0, src_abs = 0, bound = 0;
      for (std::size_t e = 0; e < K; ++e) {
        const real h = 0.5 * loop.slab->ds(static_cast<index_t>(e));
        for (std::size_t k = 0; k <= Mx; ++k) {
          const auto q = loop.slab->value(static_cast<index_t>(e), xg[k]);
          const auto a = loop.slab->fields_at(static_cast<index_t>(e), xg[k]);
          const real S = loop.slab->law().source(q, a)[c];
          src += h * cc[k] * S;
          src_abs += h * std::abs(cc[k] * S);
        }
        for (std::size_t a = 0; a < n1; ++a) {
          const std::size_t i = (e * 3 + c) * n1 + a;
          bound += h * std::abs(om[a]) * (std::abs(G[i]) + g * T[i]);
        }
      }
      bound += g * src_abs;
      std::printf("  K = %2zu  component %zu: sum of sources %.3e, round-off bound %.3e\n", K, c, src, bound);
      STDG_CHECK(std::abs(src) <= bound);
    }
    const real m0 = face_mass_flow(loop, s.w, 0);
    real spread = 0;
    for (index_t j = 0; j < loop.slab->interior_faces(); ++j)
      spread = std::max(spread, std::abs(face_mass_flow(loop, s.w, j) - m0));
    std::printf("  K = %2zu  mass flow %.12f kg/s (face-flux spread %.2e), direction %+d, lambda %.2e\n", K, m0,
                spread, m0 > 0 ? 1 : -1, s.lambda[0]);
    STDG_CHECK(m0 > 0);  // T8 R13: direction from the pump; reported
    // T8 Prop. 3.2: c^T G = 0 for the mass functional c (the border row), so at the state
    // c^T (G + b lambda) = c^T b lambda: |lambda| <= sum_i |c_i| (|H_i| + gamma_n T_i) / |c^T b|.
    const auto bd = loop.border(s.w);
    real cb = 0, lb = 0;
    for (std::size_t i = 0; i < s.w.size(); ++i) {
      cb += bd.row[i] * bd.column[i];
      lb += std::abs(bd.row[i]) * (std::abs(G[i] + bd.column[i] * s.lambda[0]) + g * T[i]);
    }
    std::printf("           |lambda| %.3e <= %.3e\n", std::abs(s.lambda[0]), lb / std::abs(cb));
    STDG_CHECK(std::abs(s.lambda[0]) <= lb / std::abs(cb));
  }
}

// Certificate behaviour (D24 section 6, T8 Def. 5.1): the certified state returns at the
// initial guess; a perturbed state does not, and repeated solves certify it again within the
// bound of T8 Prop. 5.2.
STDG_TEST(loop_certificate_behaviour) {
  Solved s(10);
  auto& loop = s.loop;
  steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(s.w)}, {loop.parameter(1.0)});
  drv.set_multipliers(s.lambda);
  const auto c0 = drv.probe(s.w);
  std::printf("  certified state: %s, max |G|/(gamma_n T) = %.3f\n", steady::to_string(c0.status),
              c0.max_scaled_residual);
  STDG_CHECK(c0.status == steady::Status::certified);
  STDG_CHECK(c0.max_scaled_residual <= 1.0);
  std::vector<real> wp = s.w;
  for (std::size_t i = 0; i < wp.size(); i += 7) wp[i] *= 1 + 1e-6;  // test input: a perturbed state
  const auto c1 = drv.probe(wp);
  std::printf("  perturbed state: %s, max |G|/(gamma_n T) = %.3e\n", steady::to_string(c1.status),
              c1.max_scaled_residual);
  STDG_CHECK(c1.status == steady::Status::not_certified);
  STDG_CHECK(c1.max_scaled_residual > 1.0);
  const auto c2 = drv.certify(wp);
  std::printf("  re-certified in %ld of at most %ld solves, max |G|/(gamma_n T) = %.3f\n", c2.calls, c2.bound,
              c2.max_scaled_residual);
  STDG_CHECK(c2.status == steady::Status::certified);
  STDG_CHECK(c2.calls >= 2 && c2.calls <= c2.bound);
}

// Calibration (issue #88 acceptance 2, T8 Alg. 8.7): the flow of the state with K* = 1 is the
// target; from K0 = 0.5 the staged calibration recovers K*. Bound: both states are certified
// roots of the same bordered system (target row exact at the manufactured state), so their
// scaled distance is at most ||Jhat^-1||_inf 2 gamma_n (Jhat = T^-1 J U, dense here).
STDG_TEST(loop_calibration_recovers_K) {
  for (const std::size_t K : {10u, 20u}) {
    const real Kstar = 1.0;
    Solved star(K, Kstar);
    STDG_CHECK(star.rep.certificate.status == steady::Status::certified);
    const real mstar = face_mass_flow(star.loop, star.w, 0);
    // Stage 1 at K0 = 0.5 from rest.
    Solved s1(K, 0.5);
    auto& loop = s1.loop;
    *loop.theta = 0.5;
    steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(s1.w)}, {loop.parameter(0.5)},
                             {loop.flow_target(0, mstar)});
    drv.set_multipliers(s1.lambda);
    std::vector<real> w = s1.w;
    const auto rep = drv.calibrate(w);
    const real Kc = rep.theta[0];
    std::printf("  K = %2zu: %s; theta %.15f (manufactured %.1f); y0 %.9f -> target %.9f; path:", K,
                steady::to_string(rep.status), Kc, Kstar, rep.y0[0], mstar);
    for (const real p : rep.path) std::printf(" %.3g", p);
    std::printf("; failed solves %ld; Sigma %.4e (scaled %.4e, sign %+d as declared: %s); admissible %s\n",
                rep.failed_solves, rep.sensitivity.sigma[0], rep.sensitivity.scaled[0], rep.sensitivity.sign[0],
                rep.sensitivity.sign_as_declared[0] ? "yes" : "no", rep.admissible[0] ? "yes" : "no");
    print_pivots("stage 2, last factorization", rep.stage2_pivots);
    std::printf("       stage 2: %ld Newton, %ld Krylov iterations: %.3f Krylov per Newton (D26 section 4)\n",
                rep.counts.newton, rep.counts.krylov, rep.counts.krylov_per_newton());
    STDG_CHECK(rep.status == steady::Status::certified);
    STDG_CHECK(rep.admissible[0]);
    STDG_CHECK(rep.sensitivity.sign_as_declared[0]);
    // D47: reported, not judged, except a zero or non-finite pivot.
    STDG_CHECK(rep.stage2_pivots.available && rep.stage2_pivots.failed_pipe < 0 && !rep.stage2_pivots.schur_failed);
    for (const real pv : rep.stage2_pivots.pipe_min_pivot) STDG_CHECK(std::isfinite(pv) && pv > 0);
    STDG_CHECK(std::isfinite(rep.stage2_pivots.schur_min_pivot) && rep.stage2_pivots.schur_min_pivot > 0);
    // Bound: x_c and the manufactured x* are approximate roots of the same stage 2 system
    // (its target row is exact at x*), with scaled residuals msr gamma_n each, so
    // |K_c - K*| / U_K <= ||Jhat^-1||_inf gamma_n (msr_c + msr_*) <= sqrt(n) gamma_n
    // (msr_c + msr_*) / sigma_min(Jhat), to first order (Jhat = T^-1 J U, stage 2, at x_c).
    const real msr_c = drv.scaled_residual(w, true);
    steady::SteadyDriver dstar(ctx(), *star.loop.sys, {star.loop.border(star.w)}, {star.loop.parameter(Kstar)},
                               {star.loop.flow_target(0, mstar)});
    dstar.set_multipliers(star.lambda);
    const real msr_s = dstar.scaled_residual(star.w, true);
    const auto rk = checked_rank(drv, w, true);
    const real g = drv.rounding_bound();
    const real bound = std::sqrt(static_cast<real>(rk.singular_vector.size())) * g * (msr_c + msr_s) / rk.sigma_min;
    std::printf("       |theta - K*| = %.3e, round-off bound %.3e (msr %.3f, %.3f; sigma_min %.3e, deficient %d)\n",
                std::abs(Kc - Kstar), bound, msr_c, msr_s, rk.sigma_min, rk.deficient);
    STDG_CHECK(!rk.deficient);
    STDG_CHECK(std::abs(Kc - Kstar) <= bound);
  }
}

// T8 R12 / Rem. 7.4: the calibrated parameter at two resolutions for one fixed target (the
// flow of the K = 10 state with K* = 1). Reported, not judged: the difference is the
// discretization error that the parameter absorbs.
STDG_TEST(loop_calibration_two_resolutions) {
  Solved star(10, 1.0);
  const real mstar = face_mass_flow(star.loop, star.w, 0);
  for (const std::size_t K : {10u, 20u}) {
    Solved s1(K, 0.5);
    steady::SteadyDriver drv(ctx(), *s1.loop.sys, {s1.loop.border(s1.w)}, {s1.loop.parameter(0.5)},
                             {s1.loop.flow_target(0, mstar)});
    drv.set_multipliers(s1.lambda);
    std::vector<real> w = s1.w;
    const auto rep = drv.calibrate(w);
    std::printf("  K = %2zu: %s, K_FORM = %.12f\n", K, steady::to_string(rep.status), rep.theta[0]);
    STDG_CHECK(rep.status == steady::Status::certified);
  }
}

// A target independent of its parameter (issue #88 acceptance 3): Sigma = 0 is reported as
// unsolvable and no stage 2 solve is made.
STDG_TEST(loop_unsolvable_calibration) {
  Solved s(10, 1.0, 1.74, /*form_loss=*/false);
  auto& loop = s.loop;
  steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(s.w)}, {loop.parameter(1.0)},
                           {loop.flow_target(0, 1.1 * face_mass_flow(loop, s.w, 0))});
  drv.set_multipliers(s.lambda);
  std::vector<real> w = s.w;
  const auto rep = drv.calibrate(w);
  std::printf("  %s: %s (Sigma = %.3e, solves %ld)\n", steady::to_string(rep.status), rep.message.c_str(),
              rep.sensitivity.sigma[0], rep.counts.solves);
  STDG_CHECK(rep.status == steady::Status::unsolvable);
  STDG_CHECK(rep.counts.solves == 0);
  STDG_CHECK(w == s.w);
}

// T8 R9 / D26: the closed loop without its border is rank deficient (T8 Prop. 3.1); with the
// level border it is not (Prop. 3.2).
STDG_TEST(loop_rank_check) {
  Solved s(10);
  auto& loop = s.loop;
  steady::SteadyDriver with(ctx(), *loop.sys, {loop.border(s.w)}, {loop.parameter(1.0)});
  with.set_multipliers(s.lambda);
  const auto r1 = checked_rank(with, s.w);
  steady::SteadyDriver without(ctx(), *loop.sys, {}, {loop.parameter(1.0)});
  const auto r0 = checked_rank(without, s.w);
  std::printf("  with border: sigma_min/sigma_max = %.3e (gamma_n %.3e) deficient %d\n", r1.ratio, r1.gamma_n,
              r1.deficient);
  std::printf("  without border: sigma_min/sigma_max = %.3e deficient %d; largest components of v_min:", r0.ratio,
              r0.deficient);
  for (const auto i : r0.largest_components) std::printf(" %td", i);
  std::printf("\n");
  STDG_CHECK(!r1.deficient);
  STDG_CHECK(r0.deficient);
}

// z*_N of T8 Rem. 6.3 (printed there as 6, 11.84, 19.16 for N = 1, 2, 3; the slab has N >= 1).
STDG_TEST(visible_growth_limits) {
  const real z1 = steady::visible_growth_limit<1>();
  const real z2 = steady::visible_growth_limit<2>(), z3 = steady::visible_growth_limit<3>();
  std::printf("  z* = %.6f %.6f %.6f\n", z1, z2, z3);
  STDG_CHECK(std::abs(z1 - 6) <= 0.5);  // printed without decimals: half the last digit
  STDG_CHECK(std::abs(z2 - 11.84) <= 0.005);
  STDG_CHECK(std::abs(z3 - 19.16) <= 0.005);
}

// Null transient (issue #88 acceptance 4, T8 Prop. 5.3, R11): from the certified state every
// slab of size Delta t_c returns at the initial guess, so the drift is exactly zero; written
// with the certificate to the WP-ACC results file.
STDG_TEST(loop_null_transient_and_evidence) {
  Solved s(10);
  auto& loop = s.loop;
  steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(s.w)}, {loop.parameter(1.0)});
  drv.set_multipliers(s.lambda);
  std::vector<real> w = s.w;
  const auto cert = drv.certify(w);
  STDG_CHECK(cert.status == steady::Status::certified);
  const real m0 = face_mass_flow(loop, w, 0);
  const real transit = L_loop * A0 * rho0 / m0;  // loop transit time (reference time)
  auto* slab = loop.slab.get();
  std::vector<steady::NullQuantity> q{
      {"MDOT", [slab] {
         auto t = slab->trace();
         return steady::face_flux(*slab, std::vector<real>(t.begin(), t.end()), 0).flux[0];
       }},
      {"P_PUMP_OUT", [slab] { return pressure(slab->value(0, 1.0), A0); }},
      {"T_HEATER_OUT", [slab] {
         const auto v = slab->value(3, 1.0);
         return (v[2] / v[0] - 0.5 * v[1] * v[1] / (v[0] * v[0])) / 717.5;
       }}};
  steady::NullTransientOptions o;
  o.duration = 10 * transit;
  const auto nt = steady::null_transient(ctx(), *slab, w, [](const svec<3>& v, const svec<n_aux>&) { return v[1] / v[0]; },
                                         q, o);
  std::printf("  dt_c %.4e s, N_t %d, z* %.4f, visible growth rate %.4e 1/s, %ld slabs, %ld initial-guess returns\n",
              nt.slab_size, nt.time_degree, nt.z_star, nt.max_visible_growth_rate, nt.slabs, nt.initial_guess_returns);
  for (const auto& [id, d] : nt.drift) std::printf("  drift %-12s %.3e\n", id.c_str(), d);
  STDG_CHECK(nt.converged);
  STDG_CHECK(nt.initial_guess_returns == nt.slabs);
  for (const auto& [id, d] : nt.drift) STDG_CHECK(d == 0);

  steady::Evidence ev;
  ev.gate = "M1";
  ev.quantities = {{"MDOT", m0}};
  ev.calibrated = steady::calibrated_values(drv.parameters());
  ev.certificate = cert;
  ev.outcome = cert.status;
  ev.null_transient = nt;
  ev.reference_times = {{"loop_transit", transit}, {"fuel_rod", 0.0}};
  const std::string js = steady::to_json(ev);
  std::printf("%s", js.c_str());
  for (const char* key : {"\"steady_state\"", "\"certificate\"", "\"status\": \"certified\"", "\"repeated_solves\"",
                          "\"max_scaled_residual\"", "\"null_transient\"", "\"duration\"", "\"reference_times\"",
                          "\"slab_size\"", "\"time_degree\"", "\"max_visible_growth_rate\"", "\"slabs\"",
                          "\"initial_guess_returns\"", "\"drift\"", "\"calibrated\"", "\"K_FORM\""})
    STDG_CHECK(js.find(key) != std::string::npos);
  steady::write_json(ev, "steady_loop_evidence.json");
}

// D48: the results file carries only certified, not_certified and stalled. Every driver outcome
// is written: the certificate of the state the run describes, not_certified with
// max_scaled_residual null if the run has none; the outcome itself goes to solver_report.
STDG_TEST(evidence_every_outcome) {
  Solved s(10);
  auto& loop = s.loop;
  struct Case {
    std::string name;
    steady::Status outcome;
    steady::Certificate cert;
    const char* written;
  };
  std::vector<Case> cases;
  {  // certified: the certified loop state
    steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(s.w)}, {loop.parameter(1.0)});
    drv.set_multipliers(s.lambda);
    std::vector<real> w = s.w;
    const auto c = drv.certify(w);
    cases.push_back({"certified", c.status, c, "certified"});
  }
  {  // not_certified: the probe of a perturbed state
    steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(s.w)}, {loop.parameter(1.0)});
    drv.set_multipliers(s.lambda);
    std::vector<real> w = s.w;
    w[1] *= 1.01;
    const auto c = drv.probe(w);
    cases.push_back({"not_certified", c.status, c, "not_certified"});
  }
  {  // failed: the wrapper form stopped at max_steps = 1; its state's certificate is written
    Loop<N> l2(10);
    std::vector<real> w = l2.start();
    steady::SteadyDriver drv(ctx(), *l2.sys, {l2.border(w)}, {l2.parameter(1.0)});
    steady::ContinuationOptions o;
    o.method = steady::Continuation::wrapper;
    o.ptc.max_steps = 1;
    const auto rep = drv.continuation(w, o);
    STDG_CHECK(rep.status == steady::Status::failed);
    cases.push_back({"failed", rep.status, rep.certificate, "not_certified"});
  }
  {  // unsolvable: no stage 2 solve, no certificate
    Solved u(10, 1.0, 1.74, /*form_loss=*/false);
    steady::SteadyDriver drv(ctx(), *u.loop.sys, {u.loop.border(u.w)}, {u.loop.parameter(1.0)},
                             {u.loop.flow_target(0, 1.1 * face_mass_flow(u.loop, u.w, 0))});
    drv.set_multipliers(u.lambda);
    std::vector<real> w = u.w;
    const auto rep = drv.calibrate(w);
    STDG_CHECK(rep.status == steady::Status::unsolvable && rep.certificate.calls == 0);
    cases.push_back({"unsolvable", rep.status, rep.certificate, "not_certified"});
  }
  {  // stalled: the status as the driver reports it (Algorithm 4.8 / target path)
    steady::Certificate c;
    c.status = steady::Status::stalled;
    c.calls = 1;
    c.max_scaled_residual = 2;
    cases.push_back({"stalled", steady::Status::stalled, c, "stalled"});
  }
  for (const auto& c : cases) {
    steady::Evidence ev;
    ev.gate = "M1";
    ev.quantities = {{"MDOT", face_mass_flow(loop, s.w, 0)}};
    ev.certificate = c.cert;
    ev.outcome = c.outcome;
    ev.reference_times = {{"loop_transit", 1.0}, {"fuel_rod", 0.0}};
    const std::string js = steady::to_json(ev);
    const std::string want = std::string("\"status\": \"") + c.written + "\"";
    const std::string outcome = std::string("\"outcome\": \"") + steady::to_string(c.outcome) + "\"";
    std::printf("  %-14s -> certificate %s, calls %ld%s\n", c.name.c_str(), c.written, c.cert.calls,
                c.cert.calls == 0 ? ", max_scaled_residual null" : "");
    STDG_CHECK(js.find(want) != std::string::npos);
    STDG_CHECK(js.find(outcome) != std::string::npos);
    for (const char* bad : {"\"status\": \"failed\"", "\"status\": \"unsolvable\""})
      STDG_CHECK(js.find(bad) == std::string::npos);
    STDG_CHECK((c.cert.calls == 0) == (js.find("\"max_scaled_residual\": null") != std::string::npos));
    STDG_CHECK(js.find("\"null_transient\": null") != std::string::npos);  // not run: not available
    steady::write_json(ev, "steady_outcome_" + c.name + ".json");
  }
}

int main() { return stdg::test::run_all(); }
