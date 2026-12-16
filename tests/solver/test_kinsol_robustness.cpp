// Robustness of the KINSOL wrapper: non-finite residuals (NaN/Inf), stalled
// iterations (KIN_STEP_LT_STPTOL), and the default maximum Newton step.
//
// KINSOL computes norms with max/sqrt operations that silently drop NaN, so
// without the wrapper's scan a NaN residual at the initial guess is reported
// as KIN_INITIAL_GUESS_OK, and an all-Inf residual did not terminate (review
// of PR #18). Every test here has a wall-clock bound.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "stdg/solver/kinsol_solver.hpp"
#include "test_util.hpp"

using stdg::index_t;
using stdg::real;
namespace sv = stdg::solver;
using sv::CallbackStatus;
using sv::SolveStatus;

namespace {

std::size_t uz(index_t i) { return static_cast<std::size_t>(i); }
constexpr real nan_v = std::numeric_limits<real>::quiet_NaN();
constexpr real inf_v = std::numeric_limits<real>::infinity();

/// Runs a solve and checks it returned within `seconds`.
sv::SolveResult timed_solve(sv::KinsolSolver& s, std::span<real> u, double seconds = 5.0) {
  const auto t0 = std::chrono::steady_clock::now();
  auto r = s.solve(u);
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("    -> %s, %.3f s, nfe=%ld, rejected=%ld\n", r.message.c_str(), dt,
              r.stats.residual_evaluations, r.stats.nonfinite_residuals);
  STDG_CHECK(dt < seconds);
  return r;
}

/// F_i = u_i - 1, with a hook that may overwrite f.
sv::NonlinearProblem shifted_identity(index_t n, std::function<void(std::span<real>)> poison) {
  sv::NonlinearProblem p;
  p.size = n;
  p.residual = [n, poison](std::span<const real> u, std::span<real> f) {
    for (index_t i = 0; i < n; ++i) f[uz(i)] = u[uz(i)] - 1.0;
    poison(f);
    return CallbackStatus::ok;
  };
  return p;
}

}  // namespace

STDG_TEST(nan_in_one_component_at_root) {
  sv::Context ctx;
  for (auto strat : {sv::Strategy::newton, sv::Strategy::line_search, sv::Strategy::fixed_point}) {
    sv::KinsolOptions o;
    o.strategy = strat;
    sv::KinsolSolver s(ctx, shifted_identity(10, [](std::span<real> f) { f[3] = nan_v; }), o);
    std::vector<real> u(10, 1.0);  // exactly the root of the finite components
    const auto r = timed_solve(s, u);
    STDG_CHECK(!r.converged());
    STDG_CHECK(r.status == SolveStatus::nonfinite_residual);
    STDG_CHECK(r.nonfinite_index == 3);
    STDG_CHECK(r.flag < 0);
  }
}

STDG_TEST(all_nan_and_all_inf) {
  sv::Context ctx;
  for (real bad : {nan_v, inf_v, -inf_v}) {
    sv::KinsolSolver s(ctx, shifted_identity(30, [bad](std::span<real> f) {
                         for (auto& x : f) x = bad;
                       }),
                       {});
    std::vector<real> u(30, 0.25);
    const auto r = timed_solve(s, u);
    STDG_CHECK(!r.converged());
    STDG_CHECK(r.status == SolveStatus::nonfinite_residual);
    STDG_CHECK(r.nonfinite_index == 0);
    STDG_CHECK(r.stats.residual_evaluations == 1);  // stopped at the first evaluation
  }
}

// F(u) = atan(u) on a model whose residual is only defined for |u| <= 3
// (Inf outside, as for a state outside an EOS table). Newton from u0 = 1.5
// oscillates with growing amplitude: 1.5 -> -1.69 -> 2.32 -> -5.1, the third
// step leaves the domain. The non-finite residual must make KINSOL shorten
// the step (full Newton: halving; line search: backtracking) and then converge
// to the root 0, or fail cleanly - never report success with a bad value.
STDG_TEST(inf_appears_after_newton_step) {
  sv::Context ctx;
  for (auto strat : {sv::Strategy::newton, sv::Strategy::line_search}) {
    sv::NonlinearProblem p;
    p.size = 1;
    p.residual = [](std::span<const real> u, std::span<real> f) {
      f[0] = std::abs(u[0]) <= 3.0 ? std::atan(u[0]) : inf_v;
      return CallbackStatus::ok;
    };
    sv::KinsolOptions o;
    o.strategy = strat;
    o.fnorm_tol = 1e-12;
    sv::KinsolSolver s(ctx, std::move(p), o);
    std::vector<real> u = {1.5};
    std::printf("  %s:\n", strat == sv::Strategy::newton ? "newton" : "line_search");
    const auto r = timed_solve(s, u);
    if (r.converged()) {
      STDG_CHECK_CLOSE(u[0], 0.0, 1e-11);
    } else {
      STDG_CHECK(r.status == SolveStatus::nonfinite_residual || r.status == SolveStatus::failed);
    }
    STDG_CHECK(std::isfinite(u[0]));
    if (strat == sv::Strategy::newton) {
      STDG_CHECK(r.stats.nonfinite_residuals > 0);  // the overshoot was actually rejected
      STDG_CHECK(r.converged());                     // and halving recovered
    }
  }
}

// Fixed point: KINSOL 7.9.0 ignores positive (recoverable) returns in KIN_FP;
// the wrapper therefore stops on the first non-finite G(u).
STDG_TEST(fixed_point_nan_after_some_iterations) {
  sv::Context ctx;
  int calls = 0;
  sv::NonlinearProblem p;
  p.size = 4;
  p.residual = [&calls](std::span<const real> u, std::span<real> g) {
    for (std::size_t i = 0; i < 4; ++i) g[i] = 0.9 * u[i] + 0.1;
    if (++calls >= 5) g[2] = nan_v;
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::fixed_point;  // plain FP: contraction 0.9, would need ~250 steps
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u(4, 0.0);
  const auto r = timed_solve(s, u);
  STDG_CHECK(r.status == SolveStatus::nonfinite_residual);
  STDG_CHECK(r.nonfinite_index == 2);
  STDG_CHECK(calls == 5);
}

// F(u) = u^2 (double root): Newton converges only linearly (u halves per
// step). With scaled_step_tol = 1e-3 the step test fires while F ~ 1e-7 is far
// above fnorm_tol = 1e-14. The last step is a full Newton step, but the iterate
// fails KINSOL's residual test, which is evaluated first at the returned iterate
// (kinsol.c:1849-1875): `step_tolerance`, not converged (PLAN.md D24, ADR 0024 §1),
// and not `stalled`.
STDG_TEST(step_tolerance_after_full_step_is_not_converged) {
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    f[0] = u[0] * u[0];
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::newton;
  o.scaled_step_tol = 1e-3;
  o.fnorm_tol = 1e-14;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u = {1.0};
  const auto r = timed_solve(s, u);
  STDG_CHECK(r.flag == 2);  // KIN_STEP_LT_STPTOL
  STDG_CHECK(r.status == SolveStatus::step_tolerance);
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.stats.fnorm_inf > r.fnorm_tol);
  STDG_CHECK(r.stats.fnorm_inf == u[0] * u[0]);  // recomputed at the returned iterate
  STDG_CHECK(r.stats.fnorm == r.stats.fnorm_inf);
  STDG_CHECK(r.message.find("full Newton step") != std::string::npos);
  STDG_CHECK(std::abs(u[0]) <= 2e-3);  // within the step tolerance of the root 0
}

// Same system, but every step is capped by max_newton_step (u_scale = 1e6, maximum
// scaled step 1, i.e. |du| = 1e-6): the step test fires on a shortened step far from
// the root. That is a stall, not convergence.
STDG_TEST(step_tolerance_stall_is_not_convergence) {
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    f[0] = u[0] * u[0];
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::newton;
  o.scaled_step_tol = 1e-3;
  o.fnorm_tol = 1e-14;
  o.u_scale = {1e6};
  o.max_newton_step = 1.0;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u = {1.0};
  const auto r = timed_solve(s, u);
  STDG_CHECK(r.flag == 2);  // KIN_STEP_LT_STPTOL
  STDG_CHECK(r.status == SolveStatus::stalled);
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.stats.fnorm_inf > r.fnorm_tol);
  STDG_CHECK(r.stats.fnorm_inf == u[0] * u[0]);
  STDG_CHECK(u[0] > 0.9);
}

// Default max Newton step: a monotone cubic system with root of norm ~ 30 from
// u0 = 0 converges with the wrapper default; KINSOL's own default
// (max(1000 ||u0||, 1) = 1) is reproduced by setting max_newton_step = 1 and
// fails with KIN_MXNEWT_5X_EXCEEDED.
STDG_TEST(default_max_newton_step_handles_zero_guess) {
  sv::Context ctx;
  constexpr index_t n = 30;
  auto make = [] {
    sv::NonlinearProblem p;
    p.size = n;
    p.residual = [](std::span<const real> u, std::span<real> f) {
      for (index_t i = 0; i < n; ++i) {
        const real x = u[uz(i)];
        f[uz(i)] = x * x * x / 100.0 + x - (5.0 + static_cast<real>(i));
      }
      return CallbackStatus::ok;
    };
    return p;
  };
  {
    sv::KinsolOptions o;
    o.fnorm_tol = 1e-12;
    sv::KinsolSolver s(ctx, make(), o);
    std::vector<real> u(uz(n), 0.0);
    const auto r = timed_solve(s, u);
    STDG_CHECK(r.converged());
    for (index_t i = 0; i < n; ++i) {
      const real x = u[uz(i)];
      STDG_CHECK_CLOSE(x * x * x / 100.0 + x, 5.0 + static_cast<real>(i), 1e-10);
    }
  }
  {
    sv::KinsolOptions o;
    o.strategy = sv::Strategy::newton;
    o.max_newton_step = 1.0;
    sv::KinsolSolver s(ctx, make(), o);
    std::vector<real> u(uz(n), 0.0);
    const auto r = timed_solve(s, u);
    STDG_CHECK(r.flag == -7);  // KIN_MXNEWT_5X_EXCEEDED
    STDG_CHECK(r.status == SolveStatus::failed);
  }
}

int main() { return stdg::test::run_all(); }
