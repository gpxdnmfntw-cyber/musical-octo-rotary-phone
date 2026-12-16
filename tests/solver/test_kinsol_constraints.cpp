// Positivity constraints (KINSetConstraints).
//
// F_i(u) = ln|u_i| - ln c_i has the two roots u_i = +c_i and u_i = -c_i.
// Newton's iteration u <- u - u ln(|u|/c) started at u0 = c e^{1.5} overshoots
// to u1 = -0.5 u0 < 0 and then converges to the spurious negative root -c.
// With the constraint u > 0 KINSOL shortens every step that would leave the
// feasible set (u_new = u + 0.9 * min_i(|u_i|/|p_i|) p on violation), and
// Newton converges to the physical root +c. This mimics the positivity of
// volume fractions, densities and pressures in the Baer-Nunziato system.

#include <cmath>
#include <cstdio>
#include <vector>

#include "stdg/solver/kinsol_solver.hpp"
#include "test_util.hpp"

using stdg::index_t;
using stdg::real;
namespace sv = stdg::solver;
using sv::CallbackStatus;

namespace {

constexpr index_t n = 10;
std::size_t uz(index_t i) { return static_cast<std::size_t>(i); }

real c(index_t i) { return 1.0 + 0.1 * static_cast<real>(i); }

struct Recorder {
  bool visited_nonpositive = false;
};

sv::NonlinearProblem log_problem(Recorder& rec) {
  sv::NonlinearProblem p;
  p.size = n;
  p.residual = [&rec](std::span<const real> u, std::span<real> f) {
    for (index_t i = 0; i < n; ++i) {
      if (u[uz(i)] <= 0.0) rec.visited_nonpositive = true;
      if (u[uz(i)] == 0.0) return CallbackStatus::recoverable;  // ln|0| undefined
      f[uz(i)] = std::log(std::abs(u[uz(i)])) - std::log(c(i));
    }
    return CallbackStatus::ok;
  };
  // Diagonal Jacobian 1/u_i as (exact) block-Jacobi with 1x1 blocks.
  p.block_sizes.assign(uz(n), 1);
  p.block_jacobian = [](std::span<const real> u, std::span<const real>, sv::BlockJacobi& P) {
    for (index_t e = 0; e < P.num_blocks(); ++e) P.block(e)[0] = 1.0 / u[uz(e)];
    return CallbackStatus::ok;
  };
  return p;
}

std::vector<real> initial_guess() {
  std::vector<real> u(uz(n));
  for (index_t i = 0; i < n; ++i) u[uz(i)] = c(i) * std::exp(1.5);
  return u;
}

sv::KinsolOptions base_options() {
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::newton;
  o.fnorm_tol = 1e-12;
  o.max_setup_calls = 1;
  return o;
}

}  // namespace

STDG_TEST(unconstrained_newton_finds_negative_root) {
  sv::Context ctx;
  Recorder rec;
  sv::KinsolSolver solver(ctx, log_problem(rec), base_options());
  auto u = initial_guess();
  const auto r = solver.solve(u);
  std::printf("  unconstrained: flag=%d newton=%ld u[0]=%.15g\n", r.flag,
              r.stats.nonlinear_iterations, u[0]);
  STDG_CHECK(r.converged());
  STDG_CHECK(rec.visited_nonpositive);
  for (index_t i = 0; i < n; ++i) STDG_CHECK_CLOSE(u[uz(i)], -c(i), 1e-10);
}

STDG_TEST(positivity_constraint_finds_physical_root) {
  sv::Context ctx;
  for (real code : {sv::constraint::positive, sv::constraint::nonnegative}) {
    Recorder rec;
    auto o = base_options();
    o.constraints.assign(uz(n), code);
    sv::KinsolSolver solver(ctx, log_problem(rec), o);
    auto u = initial_guess();
    const auto r = solver.solve(u);
    std::printf("  constraint %+.0f: flag=%d newton=%ld u[0]=%.15g\n", code, r.flag,
                r.stats.nonlinear_iterations, u[0]);
    STDG_CHECK(r.converged());
    STDG_CHECK(!rec.visited_nonpositive);  // residual never evaluated outside u > 0
    for (index_t i = 0; i < n; ++i) STDG_CHECK_CLOSE(u[uz(i)], c(i), 1e-10);
  }
}

STDG_TEST(constraint_also_with_line_search) {
  sv::Context ctx;
  Recorder rec;
  auto o = base_options();
  o.strategy = sv::Strategy::line_search;
  o.constraints.assign(uz(n), sv::constraint::positive);
  sv::KinsolSolver solver(ctx, log_problem(rec), o);
  auto u = initial_guess();
  const auto r = solver.solve(u);
  STDG_CHECK(r.converged());
  STDG_CHECK(!rec.visited_nonpositive);
  for (index_t i = 0; i < n; ++i) STDG_CHECK_CLOSE(u[uz(i)], c(i), 1e-10);
}

STDG_TEST(infeasible_initial_guess_is_rejected) {
  sv::Context ctx;
  Recorder rec;
  auto o = base_options();
  o.constraints.assign(uz(n), sv::constraint::positive);
  sv::KinsolSolver solver(ctx, log_problem(rec), o);
  auto u = initial_guess();
  u[3] = -1.0;
  const auto r = solver.solve(u);
  std::printf("  infeasible guess: flag=%d message=%s\n", r.flag, r.message.c_str());
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.flag == -2);  // KIN_ILL_INPUT
  STDG_CHECK(!r.message.empty());
}

int main() { return stdg::test::run_all(); }
