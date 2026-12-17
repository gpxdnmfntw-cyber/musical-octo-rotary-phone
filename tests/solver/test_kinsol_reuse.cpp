// Preconditioner reuse across Newton iterations and solves (KinsolOptions::reuse; WP-PERF,
// issues #108, #139, #154; ADR 0052 §4, §5). The tests check the mechanism: which solves start
// on held factors, when the counted rules refresh them, and that every solve is still judged by
// KINSOL's own residual test. No tuned value is asserted (D24 §2).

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

std::size_t uz(index_t i) { return static_cast<std::size_t>(i); }

// A sequence of "slabs": F_i(u) = (d + c) u_i - q u_i^2 - u_{i-1} - 2 u_{i+1} - b_i, with the
// parameter c set per solve (it plays the part of a changed slab). q = 0 makes it linear.
// The preconditioner is one dense block, i.e. the exact Jacobian at the setup point.
struct Seq {
  index_t n = 8;
  real d = 6.0, c = 0.0, q = 0.2;
  std::vector<real> b;
  long setups = 0;
  Seq() : b(uz(n)) {
    for (index_t i = 0; i < n; ++i) b[uz(i)] = 1.0 + 0.2 * std::sin(0.9 * static_cast<real>(i));
  }
  sv::NonlinearProblem problem() {
    sv::NonlinearProblem p;
    p.size = n;
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      for (index_t i = 0; i < n; ++i) {
        const real um = i > 0 ? u[uz(i - 1)] : 0.0;
        const real up = i + 1 < n ? u[uz(i + 1)] : 0.0;
        f[uz(i)] = (d + c) * u[uz(i)] - q * u[uz(i)] * u[uz(i)] - um - 2.0 * up - b[uz(i)];
      }
      return CallbackStatus::ok;
    };
    p.jac_times_vec = [this](std::span<const real> u, std::span<const real> v, std::span<real> jv, bool) {
      for (index_t i = 0; i < n; ++i) {
        const real vm = i > 0 ? v[uz(i - 1)] : 0.0;
        const real vp = i + 1 < n ? v[uz(i + 1)] : 0.0;
        jv[uz(i)] = (d + c - 2.0 * q * u[uz(i)]) * v[uz(i)] - vm - 2.0 * vp;
      }
      return CallbackStatus::ok;
    };
    p.block_sizes = {n};
    p.block_jacobian = [this](std::span<const real> u, std::span<const real>, sv::BlockJacobi& P) {
      ++setups;
      auto B = P.block(0);
      for (index_t i = 0; i < n; ++i) {
        B[uz(i * n + i)] = d + c - 2.0 * q * u[uz(i)];
        if (i > 0) B[uz(i * n + i - 1)] = -1.0;
        if (i + 1 < n) B[uz(i * n + i + 1)] = -2.0;
      }
      return CallbackStatus::ok;
    };
    return p;
  }
};

void print(const char* name, const sv::SolveResult& r) {
  std::printf("  %-28s %-10s nni=%ld nli=%ld setups=%ld held=%ld budget=%ld retry=%ld |F|inf=%.2e\n", name,
              sv::to_string(r.status), r.stats.nonlinear_iterations, r.stats.linear_iterations,
              r.stats.preconditioner_setups, r.stats.held_starts, r.stats.budget_refreshes,
              r.stats.failure_refreshes, r.stats.fnorm_inf);
}

}  // namespace

STDG_TEST(default_sets_up_every_solve) {
  sv::Context ctx;
  Seq s;
  sv::KinsolSolver kin(ctx, s.problem());
  std::vector<real> u(uz(s.n), 0.0);
  for (int k = 0; k < 3; ++k) {
    s.c = 0.1 * k;
    const auto r = kin.solve(u);
    print("default", r);
    STDG_CHECK(r.converged());
    STDG_CHECK(r.stats.preconditioner_setups >= 1);
    STDG_CHECK(r.stats.held_starts == 0);
  }
  STDG_CHECK(!kin.holds_preconditioner());
}

STDG_TEST(hold_starts_on_held_factors) {
  sv::Context ctx;
  Seq s;
  sv::KinsolOptions o;
  o.reuse.hold = true;
  sv::KinsolSolver kin(ctx, s.problem(), o);
  std::vector<real> u(uz(s.n), 0.0);
  s.c = 0.0;
  auto r = kin.solve(u);
  print("hold, first", r);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.stats.held_starts == 0);  // nothing to hold yet
  STDG_CHECK(r.stats.preconditioner_setups >= 1);
  STDG_CHECK(kin.holds_preconditioner());
  for (int k = 1; k < 4; ++k) {
    s.c = 0.01 * k;  // a nearby system: the held factors are a good preconditioner
    r = kin.solve(u);
    print("hold, next", r);
    STDG_CHECK(r.converged());  // KINSOL's residual test, unchanged
    STDG_CHECK(r.stats.held_starts == 1);
  }
  // invalidate_preconditioner(): the next solve sets up at its initial guess.
  kin.invalidate_preconditioner();
  STDG_CHECK(!kin.holds_preconditioner());
  r = kin.solve(u);
  print("after invalidate", r);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.stats.held_starts == 0);
  STDG_CHECK(r.stats.preconditioner_setups >= 1);
}

STDG_TEST(krylov_budget_refreshes_stale_factors) {
  sv::Context ctx;
  Seq s;
  sv::KinsolOptions o;
  o.reuse.hold = true;
  o.reuse.krylov_budget = 1;
  // D16 override, reason: a mechanism test. A tight constant forcing term makes a linear solve on
  // stale factors need more than one GMRES iteration, so that the budget is reached.
  o.eta_constant = 1e-12;
  sv::KinsolSolver kin(ctx, s.problem(), o);
  std::vector<real> u(uz(s.n), 0.0);
  auto r = kin.solve(u);
  STDG_CHECK(r.converged());  // stale factors of earlier Newton iterations count as well
  s.c = 3.0;  // far from the held linearization
  const long before = s.setups;
  r = kin.solve(u);
  print("budget 1, changed system", r);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.stats.held_starts == 1);
  STDG_CHECK(r.stats.budget_refreshes >= 1);
  STDG_CHECK(r.stats.preconditioner_setups >= r.stats.budget_refreshes);
  STDG_CHECK(s.setups - before == r.stats.preconditioner_setups);
}

STDG_TEST(failure_on_held_factors_is_repeated_with_a_fresh_setup) {
  // Linear system (q = 0), one GMRES iteration per Newton iteration, one Newton iteration: with
  // fresh exact factors the solve converges, with factors of a different system it cannot.
  sv::Context ctx;
  Seq s;
  s.q = 0.0;
  sv::KinsolOptions o;
  o.reuse.hold = true;
  // D16 override, reason: a mechanism test. One GMRES and one Newton iteration make a solve on
  // held factors of another system fail, and one on fresh exact factors converge.
  o.krylov_max_dim = 1;
  o.krylov_max_restarts = 0;
  o.max_iterations = 1;
  sv::KinsolSolver kin(ctx, s.problem(), o);
  std::vector<real> u(uz(s.n), 0.0);
  auto r = kin.solve(u);
  print("linear, fresh", r);
  STDG_CHECK(r.converged());
  s.c = 3.0;
  std::fill(u.begin(), u.end(), 0.0);
  r = kin.solve(u);
  print("linear, held then retry", r);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.stats.held_starts == 1);
  STDG_CHECK(r.stats.failure_refreshes == 1);
  // Without the retry the held attempt is reported as it is.
  sv::PreconditionerReuse no_retry = o.reuse;
  no_retry.refresh_on_failure = false;
  kin.set_reuse(no_retry);
  s.c = 0.0;
  std::fill(u.begin(), u.end(), 0.0);
  r = kin.solve(u);
  print("linear, held, no retry", r);
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.stats.failure_refreshes == 0);
}

STDG_TEST(pseudo_transient_factors_are_not_held) {
  sv::Context ctx;
  Seq s;
  sv::KinsolOptions o;
  o.reuse.hold = true;
  o.ptc.mode = sv::PtcMode::only;
  sv::KinsolSolver kin(ctx, s.problem(), o);
  std::vector<real> u(uz(s.n), 0.0);
  const auto r = kin.solve(u);
  print("ptc only", r);
  STDG_CHECK(r.converged());
  // Pseudo-transient steps set up with a shift; a shifted factorization is never held, so only a
  // polish call after an unshifted setup could start on held factors.
  STDG_CHECK(r.stats.held_starts <= r.stats.ptc_polish_attempts);
}

int main() { return stdg::test::run_all(); }
