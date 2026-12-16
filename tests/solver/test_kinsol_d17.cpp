// KINSOL wrapper additions for the solver scaling of PLAN.md D17 (ADR 0017): counter of
// returns at the initial guess (KIN_INITIAL_GUESS_OK), separate pseudo-transient mass
// (PtcOptions::mass, NonlinearProblem::ptc_mass). KINSOL default tolerances (D16).

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#include "stdg/solver/kinsol_solver.hpp"
#include "stdg/solver/scaling.hpp"
#include "test_util.hpp"

using stdg::real;
namespace sv = stdg::solver;
using sv::CallbackStatus;

namespace {
/// |F(u)| at the returned iterate (the stopping test is on F with f_scale = 1).
real cubic_residual(real u) { return std::abs(u * u * u - 2 * u + 2); }

sv::NonlinearProblem cubic() {
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    f[0] = u[0] * u[0] * u[0] - 2 * u[0] + 2;
    return CallbackStatus::ok;
  };
  return p;
}
}  // namespace

// F(u) = u - 1: from the root KINSOL returns without iterating; from elsewhere it iterates.
STDG_TEST(initial_guess_returns_are_counted) {
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 2;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    f[0] = u[0] - 1;
    f[1] = u[1] + 2;
    return CallbackStatus::ok;
  };
  sv::KinsolSolver s(ctx, std::move(p));
  std::vector<real> u = {1.0, -2.0};
  auto r = s.solve(u);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.stats.initial_guess_returns == 1);
  STDG_CHECK(r.stats.nonlinear_iterations == 0);
  u = {3.0, 1.0};
  r = s.solve(u);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.stats.initial_guess_returns == 0);
  STDG_CHECK(r.stats.nonlinear_iterations >= 1);
}

// The cubic u^3 - 2u + 2 from u0 = 0 needs PTC (plain Newton cycles 0 <-> 1). The mass hook
// is called once per solve with the default mass preset, and its mass is the one used: the
// first pseudo time step with automatic dt is max(1, |u0|) / |F(u0)| = 1/2 in both runs, so
// a larger mass means a smaller first step and a different number of PTC steps is allowed,
// but both converge to the root.
STDG_TEST(ptc_mass_hook_and_option) {
  sv::Context ctx;
  int calls = 0;
  real preset = 0;
  auto p = cubic();
  p.ptc_mass = [&](std::span<const real> u0, std::span<real> m) {
    ++calls;
    preset = m[0];
    STDG_CHECK(u0.size() == 1);
    m[0] = 4.0;
  };
  sv::KinsolOptions o;
  o.ptc.mode = sv::PtcMode::only;
  o.ptc.mass = {2.0};
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u = {0.0};
  const auto r = s.solve(u);
  STDG_CHECK(r.converged() && r.used_ptc);
  STDG_CHECK(cubic_residual(u[0]) <= r.fnorm_tol && u[0] < 0);  // the only real root is negative
  STDG_CHECK(calls == 1);
  STDG_CHECK(preset == 2.0);  // PtcOptions::mass is the preset of the hook

  // Without a hook PtcOptions::mass is used; invalid masses are rejected.
  sv::KinsolOptions o2 = o;
  sv::KinsolSolver s2(ctx, cubic(), o2);
  u = {0.0};
  const auto r2 = s2.solve(u);
  STDG_CHECK(r2.converged());
  STDG_CHECK(cubic_residual(u[0]) <= r2.fnorm_tol && u[0] < 0);  // the only real root is negative
  bool threw = false;
  try {
    sv::KinsolOptions bad = o;
    bad.ptc.mass = {0.0};
    sv::KinsolSolver s3(ctx, cubic(), bad);
  } catch (const stdg::contract_violation&) {
    threw = true;
  }
  STDG_CHECK(threw);
  threw = false;
  try {
    sv::KinsolOptions bad = o;
    bad.ptc.mass = {1.0, 1.0};
    sv::KinsolSolver s3(ctx, cubic(), bad);
  } catch (const stdg::contract_violation&) {
    threw = true;
  }
  STDG_CHECK(threw);
  // A hook that returns a non-positive mass is rejected at solve().
  auto p4 = cubic();
  p4.ptc_mass = [](std::span<const real>, std::span<real> m) { m[0] = -1.0; };
  sv::KinsolSolver s4(ctx, std::move(p4), o);
  threw = false;
  u = {0.0};
  try {
    (void)s4.solve(u);
  } catch (const stdg::contract_violation&) {
    threw = true;
  }
  STDG_CHECK(threw);
}

// The mass of the PTC flow changes the iterates: with mass M the first PTC step solves
// F(u) + M (u - u0)/dt = 0. The number of accepted PTC steps for M = 1 and M = 10 differs.
STDG_TEST(ptc_mass_changes_the_flow) {
  sv::Context ctx;
  auto run = [&](real mass) {
    sv::KinsolOptions o;
    o.ptc.mode = sv::PtcMode::only;
    o.ptc.mass = {mass};
    sv::KinsolSolver s(ctx, cubic(), o);
    std::vector<real> u = {0.0};
    const auto r = s.solve(u);
    STDG_CHECK(r.converged());
    STDG_CHECK(cubic_residual(u[0]) <= r.fnorm_tol && u[0] < 0);  // the only real root is negative
    return r.stats.ptc_steps;
  };
  const long a = run(1.0), b = run(10.0);
  std::printf("  PTC steps: mass 1 -> %ld, mass 10 -> %ld\n", a, b);
  STDG_CHECK(b != a);
}

// PTC entry test (PLAN.md D24, ADR 0024 §1): an initial-guess return is counted only for
// KINSOL's own test ||f_scale F(u0)||_inf <= 0.01 fnorm_tol (kinsol.c:1186). F(u) = u - c from
// u0 = 0 with PTC from the start, default tolerance:
//  - c = 0.5 fnorm_tol (between 0.01 fnorm_tol and fnorm_tol): converged with KIN_SUCCESS and
//    zero PTC steps, not an initial-guess return;
//  - c = 0.005 fnorm_tol: KIN_INITIAL_GUESS_OK, counted;
//  - c = 2 fnorm_tol: the PTC iterates (at least one step), no initial-guess return.
STDG_TEST(ptc_entry_counts_initial_guess_only_below_kinsol_test) {
  sv::Context ctx;
  const real tol = sv::kinsol_default_fnormtol();
  auto run = [&](real c) {
    sv::NonlinearProblem p;
    p.size = 1;
    p.residual = [c](std::span<const real> u, std::span<real> f) {
      f[0] = u[0] - c;
      return CallbackStatus::ok;
    };
    sv::KinsolOptions o;
    o.ptc.mode = sv::PtcMode::only;
    sv::KinsolSolver s(ctx, std::move(p), o);
    std::vector<real> u = {0.0};
    const auto r = s.solve(u);
    std::printf("  c = %.3e fnorm_tol: %s, IG returns %ld, PTC steps %ld, fnorm_inf %.3e\n",
                c / tol, r.message.c_str(), r.stats.initial_guess_returns, r.stats.ptc_steps,
                r.stats.fnorm_inf);
    STDG_CHECK(r.fnorm_tol == tol);
    STDG_CHECK(r.used_ptc);
    return std::make_pair(r, u[0]);
  };
  {
    const auto [r, u] = run(0.5 * tol);
    STDG_CHECK(r.converged());
    STDG_CHECK(r.flag == 0);  // KIN_SUCCESS
    STDG_CHECK(r.stats.initial_guess_returns == 0);
    STDG_CHECK(r.stats.ptc_steps == 0);
    STDG_CHECK(r.stats.fnorm_inf == 0.5 * tol);
    STDG_CHECK(u == 0.0);
  }
  {
    const auto [r, u] = run(0.005 * tol);
    STDG_CHECK(r.converged());
    STDG_CHECK(r.flag == 1);  // KIN_INITIAL_GUESS_OK
    STDG_CHECK(r.stats.initial_guess_returns == 1);
    STDG_CHECK(r.stats.ptc_steps == 0);
    STDG_CHECK(u == 0.0);
  }
  {
    const auto [r, u] = run(2 * tol);
    STDG_CHECK(r.converged());
    STDG_CHECK(r.stats.initial_guess_returns == 0);
    STDG_CHECK(r.stats.ptc_steps >= 1);
    STDG_CHECK(r.stats.fnorm_inf <= tol);
  }
}

int main() { return stdg::test::run_all(); }
