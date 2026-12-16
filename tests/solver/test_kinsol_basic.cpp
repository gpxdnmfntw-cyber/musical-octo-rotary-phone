// KINSOL wrapper on small algebraic systems with known roots; error handling
// at the C boundary; RAII wrappers.

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "stdg/solver/kinsol_solver.hpp"
#include "stdg/solver/vector.hpp"
#include "test_util.hpp"

using stdg::index_t;
using stdg::real;
namespace sv = stdg::solver;
using sv::CallbackStatus;

namespace {

std::size_t uz(index_t i) { return static_cast<std::size_t>(i); }

void print_stats(const char* name, const sv::SolveResult& r) {
  std::printf("  %-34s flag=%d nni=%ld nli=%ld nfe=%ld nfeDQ=%ld npe=%ld nps=%ld njv=%ld |F|=%.3e\n",
              name, r.flag, r.stats.nonlinear_iterations, r.stats.linear_iterations,
              r.stats.residual_evaluations, r.stats.linear_residual_evaluations,
              r.stats.preconditioner_setups, r.stats.preconditioner_solves,
              r.stats.jac_times_vec_evaluations, r.stats.fnorm);
}

// x^2 + y^2 = 4, x y = 1. Root with x > y > 0:
// x^2 = 2 + sqrt(3)  =>  x = (sqrt(6) + sqrt(2))/2,  y = (sqrt(6) - sqrt(2))/2.
sv::NonlinearProblem circle_hyperbola() {
  sv::NonlinearProblem p;
  p.size = 2;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    f[0] = u[0] * u[0] + u[1] * u[1] - 4.0;
    f[1] = u[0] * u[1] - 1.0;
    return CallbackStatus::ok;
  };
  return p;
}

// Broyden tridiagonal function G_i(u) = (3 - 2 u_i) u_i - u_{i-1} - 2 u_{i+1} + 1
// (u_0 = u_{n+1} = 0), shifted so that F(u) = G(u) - G(u*) has the known root u*.
// J(u*) = tridiag(-1, 3 - 4 u*_i, -2) is nonsingular for the chosen u*.
struct Broyden {
  index_t n;
  std::vector<real> ustar, gstar;

  explicit Broyden(index_t n_) : n(n_), ustar(uz(n_)), gstar(uz(n_)) {
    for (index_t i = 0; i < n; ++i) ustar[uz(i)] = -0.5 + 0.3 * std::sin(0.7 * static_cast<real>(i));
    G(ustar, gstar);
  }
  void G(std::span<const real> u, std::span<real> g) const {
    for (index_t i = 0; i < n; ++i) {
      const real um = i > 0 ? u[uz(i - 1)] : 0.0;
      const real up = i + 1 < n ? u[uz(i + 1)] : 0.0;
      g[uz(i)] = (3.0 - 2.0 * u[uz(i)]) * u[uz(i)] - um - 2.0 * up + 1.0;
    }
  }
  sv::NonlinearProblem problem() const {
    sv::NonlinearProblem p;
    p.size = n;
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      G(u, f);
      for (index_t i = 0; i < n; ++i) f[uz(i)] -= gstar[uz(i)];
      return CallbackStatus::ok;
    };
    return p;
  }
  /// Exact Jacobian blocks (couplings across blocks dropped).
  void add_block_jacobi(sv::NonlinearProblem& p, index_t bs) const {
    p.block_sizes.assign(uz(n / bs), bs);
    p.block_jacobian = [bs](std::span<const real> u, std::span<const real>, sv::BlockJacobi& P) {
      for (index_t e = 0; e < P.num_blocks(); ++e) {
        auto B = P.block(e);
        const index_t o = P.offset(e);
        for (index_t i = 0; i < bs; ++i) {
          B[uz(i * bs + i)] = 3.0 - 4.0 * u[uz(o + i)];
          if (i > 0) B[uz(i * bs + i - 1)] = -1.0;
          if (i + 1 < bs) B[uz(i * bs + i + 1)] = -2.0;
        }
      }
      return CallbackStatus::ok;
    };
  }
  void add_exact_jv(sv::NonlinearProblem& p) const {
    p.jac_times_vec = [this](std::span<const real> u, std::span<const real> v, std::span<real> jv,
                             bool) {
      for (index_t i = 0; i < n; ++i) {
        const real vm = i > 0 ? v[uz(i - 1)] : 0.0;
        const real vp = i + 1 < n ? v[uz(i + 1)] : 0.0;
        jv[uz(i)] = (3.0 - 4.0 * u[uz(i)]) * v[uz(i)] - vm - 2.0 * vp;
      }
      return CallbackStatus::ok;
    };
  }
  real error(std::span<const real> u) const {
    real m = 0;
    for (index_t i = 0; i < n; ++i) m = std::max(m, std::abs(u[uz(i)] - ustar[uz(i)]));
    return m;
  }
};

}  // namespace

STDG_TEST(context_and_vector_raii) {
  sv::Context ctx;
  STDG_CHECK(ctx.get() != nullptr);
  sv::Vector v(ctx, 5);
  STDG_CHECK(v.size() == 5);
  for (real x : v.span()) STDG_CHECK(x == 0.0);
  v.fill(2.5);
  STDG_CHECK(N_VGetArrayPointer_Serial(v.get())[4] == 2.5);
  // Zero-copy wrap: writes through the N_Vector are visible in the caller's array.
  std::vector<real> data = {1, 2, 3};
  {
    sv::Vector w = sv::Vector::wrap(ctx, data);
    STDG_CHECK(w.data() == data.data());
    N_VScale(2.0, w.get(), w.get());
    sv::Vector moved = std::move(w);
    STDG_CHECK(w.empty());
    STDG_CHECK(moved.size() == 3);
  }
  STDG_CHECK(data[2] == 6.0);  // data survives destruction of the wrapper
}

STDG_TEST(newton_2x2_known_root) {
  sv::Context ctx;
  const real xs = (std::sqrt(6.0) + std::sqrt(2.0)) / 2.0;
  const real ys = (std::sqrt(6.0) - std::sqrt(2.0)) / 2.0;
  for (auto strat : {sv::Strategy::newton, sv::Strategy::line_search}) {
    sv::KinsolOptions opt;
    opt.strategy = strat;
    opt.fnorm_tol = 1e-13;
    sv::KinsolSolver solver(ctx, circle_hyperbola(), opt);
    std::vector<real> u = {2.0, 0.5};
    const auto r = solver.solve(u);
    print_stats(strat == sv::Strategy::newton ? "2x2 newton" : "2x2 line_search", r);
    STDG_CHECK(r.converged());
    STDG_CHECK_CLOSE(u[0], xs, 1e-12);
    STDG_CHECK_CLOSE(u[1], ys, 1e-12);
    STDG_CHECK(r.stats.nonlinear_iterations <= 10);
  }
}

// Broyden tridiagonal, n = 60: plain JFNK, JFNK with block-Jacobi (blocks of 6),
// exact J*v, SPFGMR. All must find the manufactured root.
STDG_TEST(newton_krylov_broyden_tridiagonal) {
  sv::Context ctx;
  const Broyden b(60);
  struct Case {
    const char* name;
    bool bj, jv;
    sv::KrylovMethod km;
  };
  long nli_plain = 0, nli_bj = 0;
  for (const Case c : {Case{"broyden60 JFNK spgmr", false, false, sv::KrylovMethod::spgmr},
                       Case{"broyden60 JFNK spgmr+BJ(6)", true, false, sv::KrylovMethod::spgmr},
                       Case{"broyden60 exact-Jv spgmr+BJ(6)", true, true, sv::KrylovMethod::spgmr},
                       Case{"broyden60 JFNK spfgmr+BJ(6)", true, false, sv::KrylovMethod::spfgmr}}) {
    auto p = b.problem();
    if (c.bj) b.add_block_jacobi(p, 6);
    if (c.jv) b.add_exact_jv(p);
    sv::KinsolOptions opt;
    opt.krylov = c.km;
    opt.fnorm_tol = 1e-12;
    opt.max_setup_calls = 1;
    sv::KinsolSolver solver(ctx, std::move(p), opt);
    std::vector<real> u(60, -1.0);
    const auto r = solver.solve(u);
    print_stats(c.name, r);
    STDG_CHECK(r.converged());
    STDG_CHECK_CLOSE(b.error(u), 0.0, 1e-10);
    if (c.jv) {
      STDG_CHECK(r.stats.linear_residual_evaluations == 0);  // no DQ residuals with exact J*v
      STDG_CHECK(r.stats.jac_times_vec_evaluations > 0);
    }
    if (c.bj) STDG_CHECK(r.stats.preconditioner_setups > 0 && r.stats.preconditioner_solves > 0);
    if (!c.bj) nli_plain = r.stats.linear_iterations;
    if (c.bj && !c.jv && c.km == sv::KrylovMethod::spgmr) nli_bj = r.stats.linear_iterations;
  }
  STDG_CHECK(nli_bj < nli_plain);
}

// The same solver object can be reused for a second solve (new initial guess).
STDG_TEST(solver_reuse_and_move) {
  sv::Context ctx;
  const Broyden b(12);
  auto p = b.problem();
  b.add_block_jacobi(p, 4);
  sv::KinsolOptions opt;
  opt.fnorm_tol = 1e-12;
  sv::KinsolSolver s1(ctx, std::move(p), opt);
  sv::KinsolSolver solver = std::move(s1);
  for (real guess : {-1.0, 0.0}) {
    std::vector<real> u(12, guess);
    const auto r = solver.solve(u);
    STDG_CHECK(r.converged());
    STDG_CHECK_CLOSE(b.error(u), 0.0, 1e-10);
  }
  STDG_CHECK(solver.block_preconditioner() != nullptr);
  STDG_CHECK(solver.block_preconditioner()->factorized());
}

STDG_TEST(initial_guess_already_solution) {
  sv::Context ctx;
  sv::KinsolSolver solver(ctx, circle_hyperbola(), {});
  std::vector<real> u = {(std::sqrt(6.0) + std::sqrt(2.0)) / 2.0, (std::sqrt(6.0) - std::sqrt(2.0)) / 2.0};
  const auto r = solver.solve(u);
  STDG_CHECK(r.flag == 1);  // KIN_INITIAL_GUESS_OK
  STDG_CHECK(r.converged());
}

STDG_TEST(non_convergence_is_reported_not_thrown) {
  sv::Context ctx;
  sv::KinsolOptions opt;
  opt.max_iterations = 1;
  opt.fnorm_tol = 1e-14;
  sv::KinsolSolver solver(ctx, circle_hyperbola(), opt);
  std::vector<real> u = {3.0, 0.1};
  const auto r = solver.solve(u);
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.flag == -6);  // KIN_MAXITER_REACHED
  STDG_CHECK(r.status == sv::SolveStatus::failed);
  STDG_CHECK(r.message.find("KIN_MAXITER_REACHED") != std::string::npos);
  bool threw = false;
  try {
    r.throw_if_failed();
  } catch (const sv::SolverError& e) {
    threw = e.flag() == -6;
  }
  STDG_CHECK(threw);
}

// An exception thrown inside a callback must not cross the C code of KINSOL; it
// is rethrown (same type, same message) from solve().
STDG_TEST(exceptions_cross_c_boundary_safely) {
  sv::Context ctx;
  struct MyError : std::runtime_error {
    using std::runtime_error::runtime_error;
  };
  int calls = 0;
  {
    sv::NonlinearProblem p = circle_hyperbola();
    auto base = p.residual;
    p.residual = [&calls, base](std::span<const real> u, std::span<real> f) {
      if (++calls == 3) throw MyError("boom in residual");
      return base(u, f);
    };
    sv::KinsolSolver solver(ctx, std::move(p), {});
    std::vector<real> u = {2.0, 0.5};
    bool caught = false;
    try {
      (void)solver.solve(u);
    } catch (const MyError& e) {
      caught = std::string(e.what()) == "boom in residual";
    }
    STDG_CHECK(caught);
    STDG_CHECK(calls == 3);  // KINSOL stopped at the first failing call
    // The solver remains usable after the exception.
    calls = 100;
    const auto r = solver.solve(u);
    STDG_CHECK(r.converged());
  }
  // Exception from the preconditioner setup.
  {
    const Broyden b(8);
    auto p = b.problem();
    b.add_block_jacobi(p, 4);
    p.block_jacobian = [](std::span<const real>, std::span<const real>, sv::BlockJacobi&)
        -> CallbackStatus { throw std::logic_error("boom in preconditioner"); };
    sv::KinsolSolver solver(ctx, std::move(p), {});
    std::vector<real> u(8, -1.0);
    bool caught = false;
    try {
      (void)solver.solve(u);
    } catch (const std::logic_error& e) {
      caught = std::string(e.what()) == "boom in preconditioner";
    }
    STDG_CHECK(caught);
  }
}

STDG_TEST(unrecoverable_status_stops_solver) {
  sv::Context ctx;
  sv::NonlinearProblem p = circle_hyperbola();
  int calls = 0;
  p.residual = [&calls](std::span<const real>, std::span<real> f) {
    ++calls;
    f[0] = f[1] = 1.0;
    return calls >= 2 ? CallbackStatus::unrecoverable : CallbackStatus::ok;
  };
  sv::KinsolSolver solver(ctx, std::move(p), {});
  std::vector<real> u = {1.0, 1.0};
  const auto r = solver.solve(u);
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.flag < 0);
}

// A singular element block ends the solve with KIN_LSETUP_FAIL (no exception);
// the block index is reported.
STDG_TEST(singular_block_reports_setup_failure) {
  sv::Context ctx;
  const Broyden b(12);
  auto p = b.problem();
  b.add_block_jacobi(p, 4);
  auto fill = p.block_jacobian;
  p.block_jacobian = [fill](std::span<const real> u, std::span<const real> f, sv::BlockJacobi& P) {
    const CallbackStatus st = fill(u, f, P);
    for (auto& x : P.block(1)) x = 0.0;  // element 1 singular
    return st;
  };
  sv::KinsolSolver solver(ctx, std::move(p), {});
  std::vector<real> u(12, -1.0);
  const auto r = solver.solve(u);
  std::printf("  singular block: %s\n", r.message.c_str());
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.status == sv::SolveStatus::preconditioner_failed);
  STDG_CHECK(r.flag == -11);  // KIN_LSETUP_FAIL
  STDG_CHECK(r.failed_block == 1);
  STDG_CHECK(r.message.find("block 1") != std::string::npos);
}

// Exceptions thrown from the preconditioner solve and from J*v are rethrown too.
STDG_TEST(exceptions_from_prec_solve_and_jv) {
  sv::Context ctx;
  const Broyden b(8);
  {
    auto p = b.problem();
    p.prec_solve = [](std::span<const real>, std::span<const real>, std::span<real>)
        -> CallbackStatus { throw std::domain_error("boom in prec_solve"); };
    sv::KinsolSolver solver(ctx, std::move(p), {});
    std::vector<real> u(8, -1.0);
    bool caught = false;
    try {
      (void)solver.solve(u);
    } catch (const std::domain_error& e) {
      caught = std::string(e.what()) == "boom in prec_solve";
    }
    STDG_CHECK(caught);
  }
  {
    auto p = b.problem();
    int calls = 0;
    b.add_exact_jv(p);
    auto jv = p.jac_times_vec;
    p.jac_times_vec = [&calls, jv](std::span<const real> u, std::span<const real> v,
                                   std::span<real> out, bool new_u) {
      if (++calls == 4) throw std::out_of_range("boom in jac_times_vec");
      return jv(u, v, out, new_u);
    };
    sv::KinsolSolver solver(ctx, std::move(p), {});
    std::vector<real> u(8, -1.0);
    bool caught = false;
    try {
      (void)solver.solve(u);
    } catch (const std::out_of_range& e) {
      caught = std::string(e.what()) == "boom in jac_times_vec";
    }
    STDG_CHECK(caught);
    STDG_CHECK(calls == 4);
    calls = 100;  // usable afterwards
    STDG_CHECK(solver.solve(u).converged());
  }
}

// Badly scaled two-variable system (a "pressure" ~1.5e5 Pa and a "volume
// fraction" ~2e-3) with non-uniform u_scale/f_scale. Known root (p*, a*).
//   F1 = p - p* (1 + a - a*)                 [Pa]
//   F2 = a^2 - a*^2 + 1e-12 (p - p*)         [-]
// With D_f = diag(1/p*, 1/a*^2) and D_u = diag(1/p*, 1/a*) both components are
// recovered to full relative accuracy.
STDG_TEST(non_uniform_scaling) {
  sv::Context ctx;
  const real ps = 1.5e5, as = 2e-3;
  sv::NonlinearProblem p;
  p.size = 2;
  p.residual = [=](std::span<const real> u, std::span<real> f) {
    f[0] = u[0] - ps * (1.0 + u[1] - as);
    f[1] = u[1] * u[1] - as * as + 1e-12 * (u[0] - ps);
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.u_scale = {1.0 / ps, 1.0 / as};
  o.f_scale = {1.0 / ps, 1.0 / (as * as)};
  o.fnorm_tol = 1e-12;
  sv::KinsolSolver solver(ctx, std::move(p), o);
  std::vector<real> u = {1.0e5, 1.0e-2};
  const auto r = solver.solve(u);
  std::printf("  scaled system: %s nni=%ld p=%.12g a=%.12g\n", r.message.c_str(),
              r.stats.nonlinear_iterations, u[0], u[1]);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.fnorm_tol == 1e-12);
  STDG_CHECK_CLOSE(u[0] / ps, 1.0, 1e-11);
  STDG_CHECK_CLOSE(u[1] / as, 1.0, 1e-11);
}

STDG_TEST(invalid_setup_is_rejected) {
  sv::Context ctx;
  auto expect_violation = [&](sv::NonlinearProblem p, sv::KinsolOptions o) {
    bool threw = false;
    try {
      sv::KinsolSolver s(ctx, std::move(p), std::move(o));
    } catch (const stdg::contract_violation&) {
      threw = true;
    }
    STDG_CHECK(threw);
  };
  {
    sv::NonlinearProblem p = circle_hyperbola();
    p.residual = nullptr;
    expect_violation(p, {});
  }
  {
    sv::NonlinearProblem p = circle_hyperbola();
    p.block_sizes = {1, 2};  // sum != size
    p.block_jacobian = [](std::span<const real>, std::span<const real>, sv::BlockJacobi&) {
      return CallbackStatus::ok;
    };
    expect_violation(p, {});
  }
  {
    sv::KinsolOptions o;
    o.strategy = sv::Strategy::fixed_point;
    o.constraints = {2.0, 2.0};  // fixed point + constraints: KINSOL rejects, so do we
    expect_violation(circle_hyperbola(), o);
  }
  {
    sv::KinsolOptions o;
    o.constraints = {2.0, 3.0};  // invalid code
    expect_violation(circle_hyperbola(), o);
  }
}

int main() { return stdg::test::run_all(); }
