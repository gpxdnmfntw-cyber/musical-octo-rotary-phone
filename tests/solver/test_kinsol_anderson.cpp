// Fixed-point iteration with Anderson acceleration (KIN_FP + KINSetMAA).
//
// G(u) = u - omega (A u + phi(u) - b), A = tridiag(-1, 2, -1) (n = 20),
// phi(u)_i = 0.05 tanh(u_i): a Richardson map for the monotone nonlinear system
// F(u) = A u + phi(u) - b = 0 (unique root: F' = A + diag(0.05 sech^2) is SPD).
// The eigenvalues of F' lie in [lambda_min(A), lambda_max(A) + 0.05] with
// lambda_min(A) = 2 - 2 cos(pi/21) ~ 0.0223, lambda_max(A) < 4, so with
// omega = 0.4 the map G is a contraction, G' in [-0.62, 0.992). Plain fixed-point
// iteration therefore needs O(10^3) iterations; Anderson(m) needs far fewer
// (Walker & Ni 2011). The fixed point is checked against a Newton-Krylov
// solution of F(u) = 0.

#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

#include "stdg/solver/kinsol_solver.hpp"
#include "test_util.hpp"

using stdg::index_t;
using stdg::real;
namespace sv = stdg::solver;
using sv::CallbackStatus;

namespace {

constexpr index_t n = 20;
constexpr real omega = 0.4;
std::size_t uz(index_t i) { return static_cast<std::size_t>(i); }

real rhs(index_t i) { return 0.1 * static_cast<real>(1 + (i % 3)); }

void F(std::span<const real> u, std::span<real> f) {
  for (index_t i = 0; i < n; ++i) {
    const real um = i > 0 ? u[uz(i - 1)] : 0.0;
    const real up = i + 1 < n ? u[uz(i + 1)] : 0.0;
    f[uz(i)] = -um + 2.0 * u[uz(i)] - up + 0.05 * std::tanh(u[uz(i)]) - rhs(i);
  }
}

sv::NonlinearProblem fixed_point_map() {
  sv::NonlinearProblem p;
  p.size = n;
  p.residual = [](std::span<const real> u, std::span<real> g) {
    F(u, g);
    for (index_t i = 0; i < n; ++i) g[uz(i)] = u[uz(i)] - omega * g[uz(i)];
    return CallbackStatus::ok;
  };
  return p;
}

std::vector<real> newton_reference(sv::Context& ctx) {
  sv::NonlinearProblem p;
  p.size = n;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    F(u, f);
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.fnorm_tol = 1e-13;
  o.krylov_max_dim = static_cast<int>(n);
  // KINSOL's default max step is 1000 ||u0||, clipped below at 1: with u0 = 0
  // that would cap every Newton step at length 1.
  o.max_newton_step = 1e3;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u(uz(n), 0.0);
  const auto r = s.solve(u);
  std::printf("  Newton reference: flag=%d newton=%ld krylov=%ld |F|=%.2e\n", r.flag,
              r.stats.nonlinear_iterations, r.stats.linear_iterations, r.stats.fnorm);
  r.throw_if_failed();
  return u;
}

// A posteriori bound for a contraction with constant L (2-norm, G' symmetric):
// ||u - u*||_inf <= ||u - u*||_2 <= ||G(u) - u||_2 / (1 - L)
//               <= sqrt(n) ||G(u) - u||_inf / (omega lambda_min(A)).
real error_bound(real fp_residual_inf) {
  const real lambda_min = 2.0 - 2.0 * std::cos(std::numbers::pi / static_cast<real>(n + 1));
  return std::sqrt(static_cast<real>(n)) * fp_residual_inf / (omega * lambda_min);
}

real max_diff(const std::vector<real>& a, const std::vector<real>& b) {
  real m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

}  // namespace

STDG_TEST(anderson_accelerates_fixed_point) {
  sv::Context ctx;
  const auto uref = newton_reference(ctx);
  std::vector<long> iters;
  for (long m : {0L, 1L, 3L, 5L, 10L}) {
    sv::KinsolOptions o;
    o.strategy = sv::Strategy::fixed_point;
    o.anderson_depth = m;
    o.max_iterations = 20000;
    o.fnorm_tol = 1e-11;  // on ||G(u) - u||_inf
    sv::KinsolSolver solver(ctx, fixed_point_map(), o);
    std::vector<real> u(uz(n), 0.0);
    const auto r = solver.solve(u);
    std::printf("  Anderson m=%-2ld flag=%d iterations=%ld G-evals=%ld |G(u)-u|=%.2e err=%.2e\n",
                m, r.flag, r.stats.nonlinear_iterations, r.stats.residual_evaluations,
                r.stats.fnorm, max_diff(u, uref));
    STDG_CHECK(r.converged());
    STDG_CHECK_CLOSE(max_diff(u, uref), 0.0, error_bound(o.fnorm_tol));
    iters.push_back(r.stats.nonlinear_iterations);
  }
  STDG_CHECK(iters[0] > 500);          // plain fixed point is slow here
  STDG_CHECK(iters[2] * 5 < iters[0]);  // Anderson(3)
  STDG_CHECK(iters[3] * 8 < iters[0]);  // Anderson(5)
  STDG_CHECK(iters[4] * 20 < iters[0]); // Anderson(10)
}

STDG_TEST(anderson_with_damping_and_delay) {
  sv::Context ctx;
  const auto uref = newton_reference(ctx);
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::fixed_point;
  o.anderson_depth = 5;
  o.anderson_damping = 0.8;
  o.anderson_delay = 3;
  o.max_iterations = 2000;
  o.fnorm_tol = 1e-11;
  sv::KinsolSolver solver(ctx, fixed_point_map(), o);
  std::vector<real> u(uz(n), 0.0);
  const auto r = solver.solve(u);
  std::printf("  Anderson m=5 beta=0.8 delay=3: iterations=%ld\n", r.stats.nonlinear_iterations);
  STDG_CHECK(r.converged());
  STDG_CHECK_CLOSE(max_diff(u, uref), 0.0, error_bound(o.fnorm_tol));
}

int main() { return stdg::test::run_all(); }
