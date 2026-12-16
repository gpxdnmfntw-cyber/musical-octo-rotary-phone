// 1D Bratu problem  u'' + lambda e^u = 0 on (0,1), u(0) = u(1) = 0, second-order
// finite differences, solved by Jacobian-free Newton-Krylov (KINSOL + GMRES) with
// and without element-block-Jacobi preconditioning.
//
// Exact solution (lower branch, lambda < lambda_c ~ 3.5138):
//   u(x) = -2 ln( cosh((x - 1/2) theta/2) / cosh(theta/4) ),
//   theta = sqrt(2 lambda) cosh(theta/4)  (smaller root).

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#include "stdg/solver/kinsol_solver.hpp"
#include "test_util.hpp"

using stdg::index_t;
using stdg::real;
namespace sv = stdg::solver;
using sv::CallbackStatus;

namespace {

std::size_t uz(index_t i) { return static_cast<std::size_t>(i); }

real bratu_theta(real lambda) {
  real th = 1.0;  // fixed-point iteration converges to the smaller root for lambda < lambda_c
  for (int k = 0; k < 200; ++k) th = std::sqrt(2.0 * lambda) * std::cosh(th / 4.0);
  return th;
}

real bratu_exact(real x, real theta) {
  return -2.0 * std::log(std::cosh((x - 0.5) * theta / 2.0) / std::cosh(theta / 4.0));
}

struct Bratu {
  index_t n;  // interior points
  real lambda;
  real h;
  Bratu(index_t n_, real lambda_) : n(n_), lambda(lambda_), h(1.0 / static_cast<real>(n_ + 1)) {}

  // F_i(u) = -u_{i-1} + 2 u_i - u_{i+1} - h^2 lambda exp(u_i)   (= -h^2 * FD residual)
  sv::NonlinearProblem problem() const {
    sv::NonlinearProblem p;
    p.size = n;
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      for (index_t i = 0; i < n; ++i) {
        const real um = i > 0 ? u[uz(i - 1)] : 0.0;
        const real up = i + 1 < n ? u[uz(i + 1)] : 0.0;
        f[uz(i)] = -um + 2.0 * u[uz(i)] - up - h * h * lambda * std::exp(u[uz(i)]);
      }
      return CallbackStatus::ok;
    };
    return p;
  }
  // Element-block-Jacobi: "elements" of bs consecutive points; exact diagonal
  // blocks of the Jacobian, couplings between elements dropped.
  void add_block_jacobi(sv::NonlinearProblem& p, index_t bs) const {
    p.block_sizes.assign(uz(n / bs), bs);
    p.block_jacobian = [this, bs](std::span<const real> u, std::span<const real>,
                                  sv::BlockJacobi& P) {
      for (index_t e = 0; e < P.num_blocks(); ++e) {
        auto B = P.block(e);
        const index_t o = P.offset(e);
        for (index_t i = 0; i < bs; ++i) {
          B[uz(i * bs + i)] = 2.0 - h * h * lambda * std::exp(u[uz(o + i)]);
          if (i > 0) B[uz(i * bs + i - 1)] = -1.0;
          if (i + 1 < bs) B[uz(i * bs + i + 1)] = -1.0;
        }
      }
      return CallbackStatus::ok;
    };
  }
  sv::KinsolOptions options() const {
    sv::KinsolOptions o;
    o.strategy = sv::Strategy::line_search;
    o.krylov_max_dim = static_cast<int>(n);  // no restarts: fair comparison of Krylov counts
    o.krylov_max_restarts = 0;
    o.max_setup_calls = 1;
    o.f_scale.assign(uz(n), 1.0 / (h * h));  // scaled residual = FD residual, O(1)
    o.fnorm_tol = 1e-10;
    return o;
  }
  real max_error(std::span<const real> u) const {
    const real th = bratu_theta(lambda);
    real m = 0;
    for (index_t i = 0; i < n; ++i) {
      m = std::max(m, std::abs(u[uz(i)] - bratu_exact(h * static_cast<real>(i + 1), th)));
    }
    return m;
  }
};

void print_stats(const char* name, const sv::SolveResult& r) {
  std::printf("  %-28s flag=%d newton=%ld krylov=%ld F-evals=%ld (+%ld DQ) prec-setups=%ld "
              "prec-solves=%ld |F|=%.2e\n",
              name, r.flag, r.stats.nonlinear_iterations, r.stats.linear_iterations,
              r.stats.residual_evaluations, r.stats.linear_residual_evaluations,
              r.stats.preconditioner_setups, r.stats.preconditioner_solves, r.stats.fnorm);
}

}  // namespace

STDG_TEST(bratu_exact_solution_sanity) {
  // theta for lambda = 1 (smaller root of theta = sqrt(2) cosh(theta/4)).
  const real th = bratu_theta(1.0);
  STDG_CHECK_CLOSE(th, std::sqrt(2.0) * std::cosh(th / 4.0), 1e-14);
  // u'' + e^u = 0 at a few points (second difference of the closed form).
  for (real x : {0.1, 0.37, 0.5, 0.8}) {
    const real d = 1e-4;
    const real upp =
        (bratu_exact(x + d, th) - 2.0 * bratu_exact(x, th) + bratu_exact(x - d, th)) / (d * d);
    STDG_CHECK_CLOSE(upp + std::exp(bratu_exact(x, th)), 0.0, 1e-6);
  }
  STDG_CHECK_CLOSE(bratu_exact(0.0, th), 0.0, 1e-15);
  STDG_CHECK_CLOSE(bratu_exact(1.0, th), 0.0, 1e-15);
}

// Main acceptance test: Krylov iteration counts without / with block-Jacobi.
STDG_TEST(bratu_jfnk_block_jacobi_reduces_krylov_iterations) {
  sv::Context ctx;
  const Bratu b(200, 1.0);
  struct Case {
    const char* name;
    index_t bs;  // 0 = no preconditioner
  };
  std::vector<long> nli;
  std::vector<real> ref;
  for (const Case c : {Case{"n=200 no preconditioner", 0}, Case{"n=200 block-Jacobi bs=10", 10},
                       Case{"n=200 block-Jacobi bs=25", 25}, Case{"n=200 block-Jacobi bs=50", 50},
                       Case{"n=200 single block (exact J)", 200}}) {
    auto p = b.problem();
    if (c.bs > 0) b.add_block_jacobi(p, c.bs);
    sv::KinsolSolver solver(ctx, std::move(p), b.options());
    std::vector<real> u(uz(b.n), 0.0);
    const auto r = solver.solve(u);
    print_stats(c.name, r);
    STDG_CHECK(r.converged());
    STDG_CHECK(b.max_error(u) < 5e-6);  // O(h^2) discretization error, h = 1/201
    if (ref.empty()) {
      ref = u;
    } else {
      real d = 0;
      for (std::size_t i = 0; i < u.size(); ++i) d = std::max(d, std::abs(u[i] - ref[i]));
      STDG_CHECK_CLOSE(d, 0.0, 1e-9);  // all variants solve the same discrete system
    }
    nli.push_back(r.stats.linear_iterations);
  }
  // Block-Jacobi must cut the Krylov work substantially, and monotonically with block size.
  STDG_CHECK(nli[1] * 2 < nli[0]);
  STDG_CHECK(nli[2] <= nli[1]);
  STDG_CHECK(nli[3] <= nli[2]);
  // Exact Jacobian as preconditioner: GMRES converges in one iteration per Newton step
  // (up to the difference-quotient error of J*v).
  STDG_CHECK(nli[4] <= 2 * 6);
}

// Measured order of the FD discretization through the full nonlinear solve: 2.
STDG_TEST(bratu_second_order_convergence) {
  sv::Context ctx;
  std::vector<real> err;
  // (n+1) = 50, 100, 200: h halves exactly. Block sizes must divide n.
  for (const auto& [n, bs] : {std::pair<index_t, index_t>{49, 7}, {99, 9}, {199, 1}}) {
    const Bratu b(n, 1.0);
    auto p = b.problem();
    b.add_block_jacobi(p, bs);
    sv::KinsolSolver solver(ctx, std::move(p), b.options());
    std::vector<real> u(uz(n), 0.0);
    const auto r = solver.solve(u);
    STDG_CHECK(r.converged());
    err.push_back(b.max_error(u));
  }
  for (std::size_t k = 1; k < err.size(); ++k) {
    const real order = std::log2(err[k - 1] / err[k]);
    std::printf("  max error %.3e -> %.3e, observed order %.3f\n", err[k - 1], err[k], order);
    STDG_CHECK(std::abs(order - 2.0) < 0.05);
  }
}

// Closer to the fold (lambda = 3.4 < lambda_c ~ 3.5138) the Jacobian is nearly
// singular; line search + block-Jacobi + SPFGMR still converge to the lower branch.
STDG_TEST(bratu_near_fold_spfgmr) {
  sv::Context ctx;
  const Bratu b(100, 3.4);
  auto p = b.problem();
  b.add_block_jacobi(p, 10);
  auto o = b.options();
  o.krylov = sv::KrylovMethod::spfgmr;
  o.krylov_max_dim = 50;
  o.krylov_max_restarts = 4;
  o.max_newton_step = 1e3;  // default would be max(1000 ||u0||, 1) = 1 for u0 = 0
  sv::KinsolSolver solver(ctx, std::move(p), o);
  std::vector<real> u(uz(b.n), 0.0);
  const auto r = solver.solve(u);
  print_stats("n=100 lambda=3.4 spfgmr bs=10", r);
  STDG_CHECK(r.converged());
  STDG_CHECK(b.max_error(u) < 1e-3);
}

int main() { return stdg::test::run_all(); }
