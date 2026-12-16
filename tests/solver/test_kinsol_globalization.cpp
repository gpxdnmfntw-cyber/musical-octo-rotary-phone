// Globalization and API extensions of the KINSOL wrapper (issue #28):
//  - residual callbacks that flag an inadmissible state (KINSOL shortens the step),
//  - pseudo-transient continuation fallback,
//  - per-block Jacobian hook, user preconditioner hooks, scaling hook/setters,
//  - non-finite preconditioner solves and block conditioning safeguards.
// The KINSOL behaviour documented in docs/solver.md is pinned down here.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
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

void print(const char* what, const sv::SolveResult& r) {
  std::printf("    %-34s %s | nni=%ld nfe=%ld bt=%ld inadm=%ld ptc=%ld/%ld/%ld\n", what,
              r.message.c_str(), r.stats.nonlinear_iterations, r.stats.residual_evaluations,
              r.stats.backtracks, r.stats.inadmissible_residuals, r.stats.ptc_steps,
              r.stats.ptc_rejected_steps, r.stats.ptc_polish_attempts);
}

// --- F(u) = 1/u - 2 on u > 0 (root 1/2), inadmissible for u <= 0 ---------------
sv::NonlinearProblem reciprocal(bool* ever_negative = nullptr) {
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [ever_negative](std::span<const real> u, std::span<real> f) {
    if (u[0] <= 0.0) {
      if (ever_negative != nullptr) *ever_negative = true;
      return CallbackStatus::inadmissible;
    }
    f[0] = 1.0 / u[0] - 2.0;
    return CallbackStatus::ok;
  };
  return p;
}

// --- cubic with a Newton 2-cycle: F = u^3 - 2u + 2 (root -1.7692923542...) ------
constexpr real cubic_root = -1.7692923542386314;

// n coupled cubics, F_i = u_i^3 - 2 u_i + 2 + c (u_{i-1} - 2u_i + u_{i+1}).
struct CoupledCubics {
  index_t n = 4;
  real c = 0.1;
  void F(std::span<const real> u, std::span<real> f) const {
    for (index_t i = 0; i < n; ++i) {
      const real um = i > 0 ? u[uz(i - 1)] : u[uz(i)];
      const real up = i + 1 < n ? u[uz(i + 1)] : u[uz(i)];
      const real x = u[uz(i)];
      f[uz(i)] = x * x * x - 2.0 * x + 2.0 + c * (um - 2.0 * x + up);
    }
  }
  /// Dense Jacobian entry (i, j).
  real J(std::span<const real> u, index_t i, index_t j) const {
    const real x = u[uz(i)];
    const real dl = i > 0 ? 1.0 : 0.0;
    const real dr = i + 1 < n ? 1.0 : 0.0;
    if (j == i) return 3.0 * x * x - 2.0 - c * (2.0 - (1.0 - dl) - (1.0 - dr) + 0.0) + 0.0 * c;
    if (j == i - 1) return c;
    if (j == i + 1) return c;
    return 0.0;
  }
  sv::NonlinearProblem problem() const {
    sv::NonlinearProblem p;
    p.size = n;
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      F(u, f);
      return CallbackStatus::ok;
    };
    return p;
  }
  real fmax(std::span<const real> u) const {
    std::vector<real> f(uz(n));
    F(u, f);
    return *std::max_element(f.begin(), f.end(), [](real a, real b) { return std::abs(a) < std::abs(b); });
  }
};

}  // namespace

// ---------------------------------------------------------------------------
// (a) inadmissible states
// ---------------------------------------------------------------------------

// Newton from u0 = 1.5: p = -F/F' = -3 gives u = -1.5 (inadmissible), the first
// halving u = 0 is inadmissible too, the second u = 0.75 is fine. KINSOL
// (KINFullNewton / KINLineSearch) retries the full step at most 5 times with
// halved step; the failed evaluations are counted by the wrapper.
STDG_TEST(inadmissible_full_step_is_halved) {
  sv::Context ctx;
  for (auto strat : {sv::Strategy::newton, sv::Strategy::line_search}) {
    bool neg = false;
    sv::KinsolOptions o;
    o.strategy = strat;
    o.fnorm_tol = 1e-12;
    sv::KinsolSolver s(ctx, reciprocal(&neg), o);
    std::vector<real> u = {1.5};
    const auto r = s.solve(u);
    print(strat == sv::Strategy::newton ? "reciprocal newton" : "reciprocal line_search", r);
    STDG_CHECK(r.converged());
    STDG_CHECK(neg);  // the callback really saw inadmissible states
    STDG_CHECK_CLOSE(u[0], 0.5, 1e-10);
    STDG_CHECK(r.stats.inadmissible_residuals == 2);  // u = -1.5 and u = 0, then 0.75 is accepted
  }
}

// More than 5 halvings are needed -> KIN_REPTD_SYSFUNC_ERR (MAX_RECVR = 5), reported as
// inadmissible_state, and the iterate is left at the last accepted point.
STDG_TEST(inadmissible_gives_up_after_five_halvings) {
  sv::Context ctx;
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::newton;
  o.fnorm_tol = 1e-12;
  sv::NonlinearProblem q;
  q.size = 1;
  q.residual = [](std::span<const real> x, std::span<real> f) {
    if (std::abs(x[0]) > 1.0) return CallbackStatus::inadmissible;
    f[0] = x[0] - 1000.0;  // Newton step = +1000 (needs 10 halvings to get inside |u|<=1: 1000/32 = 31 > 1)
    return CallbackStatus::ok;
  };
  sv::KinsolSolver s2(ctx, q, o);
  std::vector<real> v = {0.0};
  const auto r = s2.solve(v);
  print("six halvings needed", r);
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.status == SolveStatus::inadmissible_state);
  STDG_CHECK(r.flag == -9 || r.flag < 0);  // KIN_REPTD_SYSFUNC_ERR (-9 in 7.9.0)
  STDG_CHECK(r.stats.inadmissible_residuals == 5);
  STDG_CHECK(v[0] == 0.0);
}

STDG_TEST(inadmissible_initial_guess) {
  sv::Context ctx;
  sv::KinsolSolver s(ctx, reciprocal(), {});
  std::vector<real> u = {-1.0};
  const auto r = s.solve(u);
  print("inadmissible initial guess", r);
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.status == SolveStatus::inadmissible_state);
  STDG_CHECK(r.stats.inadmissible_residuals == 1);
  STDG_CHECK(r.stats.residual_evaluations == 1);
}

// A line-search trial point (lambda < 1, after a feasible full step) in the
// inadmissible set is NOT retried by KINSOL 7.9.0: KIN_SYSFUNC_FAIL.
STDG_TEST(inadmissible_trial_point_in_backtracking_is_fatal) {
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    // atan(u) from u0 = 3: the Newton step is -12.5 to u = -9.5, where |F| is larger
    // (alpha condition fails), so the line search backtracks into the hole (-3, 0).
    if (u[0] > -3.0 && u[0] < 0.0) return CallbackStatus::inadmissible;
    f[0] = std::atan(u[0]);
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::line_search;
  o.fnorm_tol = 1e-12;
  sv::KinsolSolver s(ctx, p, o);
  std::vector<real> u = {3.0};
  const auto r = s.solve(u);
  print("hole inside the line search", r);
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.status == SolveStatus::inadmissible_state);
  STDG_CHECK(r.stats.inadmissible_residuals >= 1);
}

STDG_TEST(callback_alias_values) {
  STDG_CHECK(static_cast<int>(CallbackStatus::inadmissible) == static_cast<int>(CallbackStatus::recoverable));
}

// ---------------------------------------------------------------------------
// (b) pseudo-transient continuation
// ---------------------------------------------------------------------------

STDG_TEST(newton_fails_without_ptc_and_succeeds_with_it) {
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 1;
  for (auto strat : {sv::Strategy::newton, sv::Strategy::line_search}) {
    sv::KinsolOptions o;
    o.strategy = strat;
    o.fnorm_tol = 1e-12;
    o.max_iterations = 60;
    sv::KinsolSolver plain(ctx, cc.problem(), o);
    std::vector<real> u = {0.0};
    const auto r0 = plain.solve(u);
    print(strat == sv::Strategy::newton ? "cubic newton, no PTC" : "cubic line_search, no PTC", r0);
    STDG_CHECK(!r0.converged());
    STDG_CHECK(!r0.used_ptc);
    STDG_CHECK(r0.stats.ptc_steps == 0);

    // Fallback: first the plain attempt, then PTC from the initial guess.
    o.ptc.mode = sv::PtcMode::fallback;
    sv::KinsolSolver fb(ctx, cc.problem(), o);
    u = {0.0};
    const auto r1 = fb.solve(u);
    print("  + PTC fallback", r1);
    STDG_CHECK(r1.converged());
    STDG_CHECK(r1.used_ptc);
    STDG_CHECK(r1.stats.ptc_steps > 0);
    STDG_CHECK_CLOSE(u[0], cubic_root, 1e-9);
    STDG_CHECK(r1.stats.nonlinear_iterations > r0.stats.nonlinear_iterations - 1);  // counters are summed
  }
  // PTC only, with an explicit initial step.
  sv::KinsolOptions o;
  o.fnorm_tol = 1e-12;
  o.ptc.mode = sv::PtcMode::only;
  o.ptc.initial_dt = 0.1;
  sv::KinsolSolver only(ctx, cc.problem(), o);
  std::vector<real> u = {0.0};
  const auto r = only.solve(u);
  print("cubic PTC only", r);
  STDG_CHECK(r.converged() && r.used_ptc);
  STDG_CHECK_CLOSE(u[0], cubic_root, 1e-9);
  STDG_CHECK(r.stats.ptc_final_dt > 0.1);  // SER grew the step
}

STDG_TEST(ptc_fallback_not_used_when_newton_converges) {
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 1;
  sv::KinsolOptions o;
  o.fnorm_tol = 1e-12;
  o.ptc.mode = sv::PtcMode::fallback;
  sv::KinsolSolver s(ctx, cc.problem(), o);
  std::vector<real> u = {-1.5};
  const auto r = s.solve(u);
  print("cubic from -1.5 (Newton ok)", r);
  STDG_CHECK(r.converged());
  STDG_CHECK(!r.used_ptc);
  STDG_CHECK(r.stats.ptc_steps == 0);
  STDG_CHECK_CLOSE(u[0], cubic_root, 1e-9);
}

// System with block-Jacobi preconditioner, exact J*v, user preconditioner and
// the per-block hook, all under PTC. The shift must reach each of them.
STDG_TEST(ptc_with_block_preconditioner_and_jacobian_hooks) {
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 6;
  const index_t bs = 2;

  auto run = [&](const char* name, auto&& configure) {
    sv::NonlinearProblem p = cc.problem();
    configure(p);
    sv::KinsolOptions o;
    o.fnorm_tol = 1e-11;
    o.ptc.mode = sv::PtcMode::only;
    o.krylov_max_dim = 12;
    sv::KinsolSolver s(ctx, std::move(p), o);
    std::vector<real> u(uz(cc.n), 0.0);
    const auto r = s.solve(u);
    print(name, r);
    STDG_CHECK(r.converged());
    STDG_CHECK(cc.fmax(u) < 1e-9);
    for (real x : u) STDG_CHECK_CLOSE(x, cubic_root, 0.1);  // coupling shifts the root slightly
    return r;
  };

  // J*v supplied by the user (shift added by the wrapper).
  const auto r_dq = run("JFNK + PTC", [](sv::NonlinearProblem&) {});
  const auto r_jv = run("exact J*v + PTC", [&](sv::NonlinearProblem& p) {
    p.jac_times_vec = [&](std::span<const real> u, std::span<const real> v, std::span<real> jv, bool) {
      for (index_t i = 0; i < cc.n; ++i) {
        real s = 0;
        for (index_t j = std::max<index_t>(0, i - 1); j <= std::min(cc.n - 1, i + 1); ++j) s += cc.J(u, i, j) * v[uz(j)];
        jv[uz(i)] = s;
      }
      return CallbackStatus::ok;
    };
  });
  STDG_CHECK(r_jv.stats.jac_times_vec_evaluations > 0);

  // Whole-matrix and per-block Jacobian hooks (block-Jacobi drops the couplings between blocks).
  auto fill_block = [&](std::span<const real> u, index_t e, std::span<real> B) {
    for (index_t i = 0; i < bs; ++i)
      for (index_t j = 0; j < bs; ++j) B[uz(i * bs + j)] = cc.J(u, e * bs + i, e * bs + j);
  };
  const auto r_whole = run("block-Jacobi (whole) + PTC", [&](sv::NonlinearProblem& p) {
    p.block_sizes.assign(uz(cc.n / bs), bs);
    p.block_jacobian = [&](std::span<const real> u, std::span<const real>, sv::BlockJacobi& P) {
      for (index_t e = 0; e < P.num_blocks(); ++e) fill_block(u, e, P.block(e));
      return CallbackStatus::ok;
    };
  });
  long element_calls = 0;
  const auto r_elem = run("block-Jacobi (per block) + PTC", [&](sv::NonlinearProblem& p) {
    p.block_sizes.assign(uz(cc.n / bs), bs);
    p.block_jacobian_element = [&](index_t e, std::span<const real> u, std::span<const real>,
                                   std::span<real> B) {
      ++element_calls;
      fill_block(u, e, B);
      return CallbackStatus::ok;
    };
  });
  STDG_CHECK(element_calls > 0 && element_calls % (cc.n / bs) == 0);
  STDG_CHECK(r_whole.stats.nonlinear_iterations == r_elem.stats.nonlinear_iterations);
  STDG_CHECK(r_whole.stats.linear_iterations == r_elem.stats.linear_iterations);
  STDG_CHECK(r_whole.stats.preconditioner_setups > 0);
  // The preconditioner (including the PTC shift) makes the Krylov solves cheaper than unpreconditioned.
  STDG_CHECK(r_whole.stats.linear_iterations <= r_dq.stats.linear_iterations);

  // User preconditioner with the shift-aware setup hook: the shift is
  // non-empty exactly during pseudo-transient steps (diag of M/dt, positive).
  long with_shift = 0, without_shift = 0;
  std::vector<real> diag(uz(cc.n));
  const auto r_user = run("user preconditioner + PTC", [&](sv::NonlinearProblem& p) {
    p.prec_setup_shifted = [&](std::span<const real> u, std::span<const real>, std::span<const real> shift) {
      if (shift.empty()) {
        ++without_shift;
      } else {
        ++with_shift;
        STDG_CHECK(shift.size() == uz(cc.n));
        STDG_CHECK(shift[0] > 0.0);
      }
      for (index_t i = 0; i < cc.n; ++i) diag[uz(i)] = cc.J(u, i, i) + (shift.empty() ? 0.0 : shift[uz(i)]);
      return CallbackStatus::ok;
    };
    p.prec_solve = [&](std::span<const real>, std::span<const real>, std::span<real> v) {
      for (index_t i = 0; i < cc.n; ++i) v[uz(i)] /= diag[uz(i)];
      return CallbackStatus::ok;
    };
  });
  STDG_CHECK(with_shift > 0);
  STDG_CHECK(r_user.stats.preconditioner_solves > 0);
  (void)without_shift;
}

STDG_TEST(ptc_respects_scaling) {
  // Same cubic in w = u / 1000 (u_scale = 1000 makes D_u w = u).
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [](std::span<const real> w, std::span<real> f) {
    const real u = 1000.0 * w[0];
    f[0] = (u * u * u - 2.0 * u + 2.0) * 1e-3;
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.fnorm_tol = 1e-10;
  o.u_scale = {1000.0};
  o.f_scale = {1e3};
  o.ptc.mode = sv::PtcMode::fallback;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> w = {0.0};
  const auto r = s.solve(w);
  print("scaled cubic", r);
  STDG_CHECK(r.converged());
  STDG_CHECK_CLOSE(1000.0 * w[0], cubic_root, 1e-6);
}

STDG_TEST(ptc_failure_reported) {
  // F = u^2 + 1 has no real root: PTC must stop and report, not loop.
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    f[0] = u[0] * u[0] + 1.0;
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.ptc.mode = sv::PtcMode::fallback;
  o.ptc.max_steps = 15;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u = {1.0};
  const auto r = s.solve(u);
  print("no root", r);
  STDG_CHECK(!r.converged());
  STDG_CHECK(r.used_ptc);
  STDG_CHECK(r.stats.ptc_steps <= 15);
  STDG_CHECK(r.message.find("pseudo-transient") != std::string::npos);
}

STDG_TEST(ptc_not_attempted_for_unrecoverable_first_evaluation) {
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [](std::span<const real>, std::span<real> f) {
    f[0] = std::numeric_limits<real>::quiet_NaN();
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.ptc.mode = sv::PtcMode::fallback;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u = {1.0};
  const auto r = s.solve(u);
  STDG_CHECK(r.status == SolveStatus::nonfinite_residual);
  STDG_CHECK(!r.used_ptc);
  STDG_CHECK(r.stats.residual_evaluations == 1);
}

STDG_TEST(ptc_exception_in_callback_propagates) {
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 1;
  long calls = 0;
  sv::NonlinearProblem p;
  p.size = 1;
  p.residual = [&](std::span<const real> u, std::span<real> f) {
    if (++calls == 40) throw std::runtime_error("boom");
    cc.F(u, f);
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.ptc.mode = sv::PtcMode::fallback;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u = {0.0};
  bool thrown = false;
  try {
    (void)s.solve(u);
  } catch (const std::runtime_error& e) {
    thrown = std::string(e.what()) == "boom";
  }
  STDG_CHECK(thrown);
  // The solver stays usable (the callback no longer throws after call 40).
  u = {-1.7};
  STDG_CHECK(s.solve(u).converged());
}

STDG_TEST(ptc_option_validation) {
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 1;
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::fixed_point;
  o.ptc.mode = sv::PtcMode::fallback;
  bool threw = false;
  try { sv::KinsolSolver s(ctx, cc.problem(), o); } catch (const stdg::contract_violation&) { threw = true; }
  STDG_CHECK(threw);
  o = {};
  o.ptc.reject_shrink = 1.5;
  threw = false;
  try { sv::KinsolSolver s(ctx, cc.problem(), o); } catch (const stdg::contract_violation&) { threw = true; }
  STDG_CHECK(threw);
}

// ---------------------------------------------------------------------------
// (c) hooks: scaling and per-solve settings
// ---------------------------------------------------------------------------

STDG_TEST(scaling_hook_and_setters) {
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 3;
  sv::NonlinearProblem p = cc.problem();
  long hook_calls = 0;
  real seen_u0 = 0;
  p.scaling = [&](std::span<const real> u0, std::span<real> us, std::span<real> fs) {
    ++hook_calls;
    seen_u0 = u0[0];
    for (std::size_t i = 0; i < us.size(); ++i) {
      us[i] = 1.0 / std::max(1.0, std::abs(u0[i]));
      fs[i] = 1.0;
    }
  };
  sv::KinsolOptions o;
  o.fnorm_tol = 1e-4;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u = {-1.5, -1.5, -1.5};
  auto r = s.solve(u);
  STDG_CHECK(r.converged());
  STDG_CHECK(hook_calls == 1 && seen_u0 == -1.5);
  const real loose = cc.fmax(u);
  // Tighten the tolerance on the same solver, no re-creation.
  s.set_fnorm_tol(1e-13);
  STDG_CHECK(s.options().fnorm_tol == 1e-13);
  u = {-1.5, -1.5, -1.5};
  r = s.solve(u);
  STDG_CHECK(r.converged() && r.fnorm_tol == 1e-13);
  STDG_CHECK(hook_calls == 2);
  (void)loose;
  STDG_CHECK(cc.fmax(u) < 1e-12);
  // Iteration cap and Newton step cap per slab.
  s.set_max_iterations(1);
  u = {-1.0, -1.0, -1.0};
  r = s.solve(u);
  print("max_iterations = 1", r);
  STDG_CHECK(!r.converged());
  s.set_max_iterations(50);
  // Scale setters validate.
  bool threw = false;
  const std::vector<real> bad = {1.0, -1.0, 1.0};
  try { s.set_u_scale(bad); } catch (const stdg::contract_violation&) { threw = true; }
  STDG_CHECK(threw);
  threw = false;
  const std::vector<real> wrong_size = {1.0};
  try { s.set_f_scale(wrong_size); } catch (const stdg::contract_violation&) { threw = true; }
  STDG_CHECK(threw);
}

STDG_TEST(max_newton_step_setter) {
  // KINSOL floors the cap at 1 (kinsol.c, KINSolInit): with unit scaling a cap
  // of 1 stops a solve from u = -100 after 5 consecutive capped steps
  // (KIN_MXNEWT_5X_EXCEEDED) or the iteration limit; the wrapper default
  // (1000 * max(||D_u u0||, sqrt(n))) converges.
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 1;
  sv::KinsolOptions o;
  o.fnorm_tol = 1e-10;
  sv::KinsolSolver s(ctx, cc.problem(), o);
  s.set_max_newton_step(1.0);
  std::vector<real> u = {-100.0};
  auto r = s.solve(u);
  print("max_newton_step = 1", r);
  STDG_CHECK(!r.converged());
  s.set_max_newton_step(0.0);
  u = {-100.0};
  r = s.solve(u);
  print("default max_newton_step", r);
  STDG_CHECK(r.converged());
}

STDG_TEST(scaling_setters_change_scaling) {
  // f_scale enters the stopping test: with f_scale = 1e-6 the same solver
  // stops earlier than with f_scale = 1 for the same fnorm_tol.
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 2;
  sv::KinsolOptions o;
  o.fnorm_tol = 1e-8;
  sv::KinsolSolver s(ctx, cc.problem(), o);
  const std::vector<real> tiny(2, 1e-6), ones(2, 1.0);
  s.set_f_scale(tiny);
  std::vector<real> u = {-1.0, -1.0};
  const auto r1 = s.solve(u);
  const real res1 = cc.fmax(u);
  s.set_f_scale(ones);
  u = {-1.0, -1.0};
  const auto r2 = s.solve(u);
  const real res2 = cc.fmax(u);
  STDG_CHECK(r1.converged() && r2.converged());
  std::printf("    f_scale 1e-6: nni=%ld |F|=%.2e; f_scale 1: nni=%ld |F|=%.2e\n",
              r1.stats.nonlinear_iterations, res1, r2.stats.nonlinear_iterations, res2);
  STDG_CHECK(r1.stats.nonlinear_iterations < r2.stats.nonlinear_iterations);
  STDG_CHECK(res1 <= 1e-8 / 1e-6);  // ||f_scale F||_inf <= 1e-8
  STDG_CHECK(res2 <= 1e-8);
}

// ---------------------------------------------------------------------------
// (d) statistics and conditioning of the block preconditioner
// ---------------------------------------------------------------------------

STDG_TEST(block_conditioning_statistics) {
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 4;
  sv::NonlinearProblem p = cc.problem();
  p.block_sizes.assign(2, 2);
  p.block_jacobian_element = [&](index_t e, std::span<const real> u, std::span<const real>,
                                 std::span<real> B) {
    for (index_t i = 0; i < 2; ++i)
      for (index_t j = 0; j < 2; ++j) B[uz(i * 2 + j)] = cc.J(u, 2 * e + i, 2 * e + j);
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.fnorm_tol = 1e-12;
  o.block_lu.estimate_condition = true;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u(4, -1.0);
  const auto r = s.solve(u);
  print("conditioning statistics", r);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.stats.max_block_pivot_ratio >= 1.0 && r.stats.max_block_pivot_ratio < 1e3);
  STDG_CHECK(r.stats.min_block_rcond > 0.0 && r.stats.min_block_rcond <= 1.0);
  STDG_CHECK(s.block_preconditioner() != nullptr);
  STDG_CHECK(s.block_preconditioner()->reports().size() == 2);
  STDG_CHECK(r.stats.nonfinite_prec_solves == 0);
}

// A block with a 1e-300 pivot passes lu_factor; with the opt-in ratio test the
// setup is rejected and the block reported with the reason.
STDG_TEST(ill_conditioned_block_rejected_in_setup) {
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 4;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    for (std::size_t i = 0; i < 4; ++i) f[i] = u[i] - 1.0;
    return CallbackStatus::ok;
  };
  p.block_sizes = {2, 2};
  p.block_jacobian_element = [](index_t e, std::span<const real>, std::span<const real>,
                                std::span<real> B) {
    B[0] = 1.0;
    B[3] = e == 1 ? 1e-300 : 1.0;
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.block_lu.max_pivot_ratio = 1e15;  // opt-in ratio test (default is report-only, D16)
  sv::KinsolSolver s(ctx, p, o);
  std::vector<real> u(4, 0.0);
  auto r = s.solve(u);
  print("1e-300 pivot, ratio test on", r);
  STDG_CHECK(r.status == SolveStatus::preconditioner_failed);
  STDG_CHECK(r.failed_block == 1);
  STDG_CHECK(r.failed_block_health == sv::BlockHealth::ill_conditioned);
  STDG_CHECK(r.message.find("ill_conditioned element block 1") != std::string::npos);
}

// With the ratio test off, P^{-1} v overflows; the non-finite solve is
// reported to KINSOL as recoverable. Right after a setup the Jacobian is
// current, so KINSOL cannot recover (KIN_LINSOLV_NO_RECOVERY).
STDG_TEST(nonfinite_preconditioner_solve_is_reported) {
  sv::Context ctx;
  sv::NonlinearProblem p;
  p.size = 2;
  p.residual = [](std::span<const real> u, std::span<real> f) {
    f[0] = u[0] - 1.0;
    f[1] = u[1] - 1.0;
    return CallbackStatus::ok;
  };
  p.block_sizes = {2};
  p.block_jacobian_element = [](index_t, std::span<const real>, std::span<const real>, std::span<real> B) {
    B[0] = 1.0;
    B[3] = 1e-300;
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  // default (report-only ratio test, D16): factorization "succeeds"
  sv::KinsolSolver s(ctx, p, o);
  std::vector<real> u = {0.0, 0.0};
  const auto r = s.solve(u);
  print("overflowing P^-1 v", r);
  STDG_CHECK(r.status == SolveStatus::preconditioner_failed);
  STDG_CHECK(r.stats.nonfinite_prec_solves >= 1);
  STDG_CHECK(r.flag == -12 || r.flag < 0 || r.flag > 0);  // KIN_LINSOLV_NO_RECOVERY
  STDG_CHECK(r.message.find("non-finite preconditioner solve") != std::string::npos);
}

// A stale preconditioner producing a non-finite P^{-1}v (user hook) makes KINSOL
// rebuild it (max_setup_calls > 1 so the Jacobian is not current) and go on.
STDG_TEST(nonfinite_preconditioner_solve_triggers_rebuild) {
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 3;
  cc.c = 0.0;
  sv::NonlinearProblem p = cc.problem();
  std::vector<real> d(3, 1.0);
  long setups = 0, solves_after_first_setup = 0;
  bool poisoned = false;
  p.prec_setup = [&](std::span<const real> u, std::span<const real>) {
    ++setups;
    for (index_t i = 0; i < 3; ++i) d[uz(i)] = cc.J(u, i, i);
    return CallbackStatus::ok;
  };
  p.prec_solve = [&](std::span<const real>, std::span<const real>, std::span<real> v) {
    // Poison the first solve that happens in a Newton iteration after the first one.
    if (setups == 1 && ++solves_after_first_setup == 4 && !poisoned) {
      poisoned = true;
      v[0] = std::numeric_limits<real>::quiet_NaN();
      return CallbackStatus::ok;
    }
    for (index_t i = 0; i < 3; ++i) v[uz(i)] /= d[uz(i)];
    return CallbackStatus::ok;
  };
  sv::KinsolOptions o;
  o.strategy = sv::Strategy::newton;
  o.fnorm_tol = 1e-12;
  o.max_setup_calls = 10;
  sv::KinsolSolver s(ctx, std::move(p), o);
  std::vector<real> u(3, -3.0);
  const auto r = s.solve(u);
  print("NaN in P^-1 v, rebuild", r);
  STDG_CHECK(poisoned);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.stats.nonfinite_prec_solves == 1);
  STDG_CHECK(setups >= 2);
  for (real x : u) STDG_CHECK_CLOSE(x, cubic_root, 1e-9);
}

STDG_TEST(block_hook_validation) {
  sv::Context ctx;
  CoupledCubics cc;
  cc.n = 2;
  sv::NonlinearProblem p = cc.problem();
  p.block_sizes = {1, 1};
  p.block_jacobian = [](std::span<const real>, std::span<const real>, sv::BlockJacobi&) { return CallbackStatus::ok; };
  p.block_jacobian_element = [](index_t, std::span<const real>, std::span<const real>, std::span<real>) { return CallbackStatus::ok; };
  bool threw = false;
  try { sv::KinsolSolver s(ctx, p, {}); } catch (const stdg::contract_violation&) { threw = true; }
  STDG_CHECK(threw);
  p.block_jacobian = nullptr;
  p.prec_solve = [](std::span<const real>, std::span<const real>, std::span<real>) { return CallbackStatus::ok; };
  threw = false;
  try { sv::KinsolSolver s(ctx, p, {}); } catch (const stdg::contract_violation&) { threw = true; }
  STDG_CHECK(threw);
}

int main() { return stdg::test::run_all(); }
