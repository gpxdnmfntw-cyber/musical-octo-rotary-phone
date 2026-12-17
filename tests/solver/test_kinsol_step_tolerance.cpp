// Regression test for issue #101 (PLAN.md D24, ADR 0024 §1): KIN_STEP_LT_STPTOL on the
// constraint path of KINSOL 7.9.0 returns an iterate at which no residual was evaluated
// (kinsol.c:1338-1342, :1829-1841, returned u = u + stepmul p at :705), and KINGetFuncNorm
// is the local fnormp, -1 in the first iteration (:459, :692). The wrapper evaluates F once
// at the returned iterate and applies KINSOL's own test ||f_scale F(u)||_inf <= fnorm_tol.
//
// Reproducer: F(u) = c (u + 1), constraint u >= 0, u0 = 1e-12, Strategy::newton, unit
// scales, default tolerances. The Newton step -(u0 + 1) is cut by the constraint to a scaled
// length below scsteptol in the first iteration.
//  - c = 1:    |F(u)| ~ 1 > fnorm_tol: not converged (`stalled`: the step was shortened by
//              the constraint), fnorm_inf = 1 recomputed at the returned iterate.
//  - c = 3e-6: |F(u)| ~ 3e-6 <= fnorm_tol = u^(1/3) ~ 6.06e-6: the returned iterate passes
//              KINSOL's test, so the solve is `converged`.

#include <cmath>
#include <cstdio>
#include <vector>

#include "stdg/solver/kinsol_solver.hpp"
#include "test_util.hpp"

using stdg::real;
namespace sv = stdg::solver;
using sv::CallbackStatus;
using sv::SolveStatus;

namespace {

struct Outcome {
  sv::SolveResult r;
  real u = 0;
};

Outcome run(real c) {
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [c](std::span<const real> u, std::span<real> f) {
    f[0] = c * (u[0] + 1);
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::newton;
  o.constraints = {sv::constraint::nonnegative};
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u = {1e-12};
  Outcome out{s.solve(u), u[0]};
  std::printf("  c = %.1e: %s; flag %d, u = %.3e, fnorm = %.6e, fnorm_inf = %.6e, fnorm_tol = %.6e\n",
              c, out.r.message.c_str(), out.r.flag, out.u, out.r.stats.fnorm,
              out.r.stats.fnorm_inf, out.r.fnorm_tol);
  return out;
}

}  // namespace

STDG_TEST(issue101_unevaluated_iterate_is_not_converged) {
  const auto [r, u] = run(1.0);
  STDG_CHECK(r.flag == 2);  // KIN_STEP_LT_STPTOL, constraint path
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.status == SolveStatus::stalled);  // shortened by the constraint
  STDG_CHECK(u >= 0 && u < 1e-12);
  STDG_CHECK(r.stats.fnorm_inf == std::abs(u + 1));  // recomputed, not KINGetFuncNorm (-1)
  STDG_CHECK(std::abs(r.stats.fnorm_inf - 1) <= 1e-12);
  STDG_CHECK(r.stats.fnorm == r.stats.fnorm_inf);
  STDG_CHECK(r.stats.fnorm_inf > r.fnorm_tol);
}

STDG_TEST(issue101_iterate_that_passes_kinsol_test_is_converged) {
  const real c = 3e-6;
  const auto [r, u] = run(c);
  STDG_CHECK(r.flag == 2);  // the same return
  STDG_CHECK(r.converged());
  STDG_CHECK(r.status == SolveStatus::converged);
  STDG_CHECK(r.stats.fnorm_inf == std::abs(c * (u + 1)));
  STDG_CHECK(std::abs(r.stats.fnorm_inf - c) <= 1e-12 * c);
  STDG_CHECK(r.stats.fnorm_inf <= r.fnorm_tol);
}

int main() { return stdg::test::run_all(); }
