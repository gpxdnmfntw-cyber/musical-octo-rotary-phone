// KINSOL wrapper. Owner: WP L0-C.
//
// C boundary rule: every callback handed to SUNDIALS is a non-throwing
// trampoline. A C++ exception from user code is stored in Impl::pending, the
// trampoline returns an unrecoverable flag (< 0) so that KINSol unwinds through
// its own C code normally, and KinsolSolver::solve rethrows the exception after
// KINSol has returned.

#include "stdg/solver/kinsol_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <numeric>
#include <string>
#include <utility>

#include <kinsol/kinsol.h>
#include <kinsol/kinsol_ls.h>
#include <sunlinsol/sunlinsol_spfgmr.h>
#include <sunlinsol/sunlinsol_spgmr.h>

#include "stdg/solver/vector.hpp"

namespace stdg::solver {

struct KinsolSolver::Impl {
  Context* ctx = nullptr;
  NonlinearProblem prob;
  KinsolOptions opt;
  void* kmem = nullptr;
  SUNLinearSolver ls = nullptr;
  Vector tmpl;
  Vector u_scale;
  Vector f_scale;
  Vector constraints;
  BlockJacobi bj;
  bool use_bj = false;
  std::exception_ptr pending;

  // Per-solve diagnostics written by the residual trampoline.
  long evaluations = 0;          // residual calls in the current solve (incl. DQ J*v)
  long nonfinite_count = 0;      // evaluations rejected for NaN/Inf
  bool last_nonfinite = false;   // most recent evaluation was rejected for NaN/Inf
  index_t nonfinite_index = -1;  // first bad component of the last rejected evaluation

  Impl() = default;
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;
  ~Impl() {
    if (kmem != nullptr) KINFree(&kmem);
    if (ls != nullptr) SUNLinSolFree(ls);
  }

  [[nodiscard]] bool newton() const noexcept { return opt.strategy != Strategy::fixed_point; }
  [[nodiscard]] bool has_prec() const noexcept {
    return use_bj || static_cast<bool>(prob.prec_solve);
  }
};

namespace {

using Impl = KinsolSolver::Impl;

/// Run user code at the C boundary: no exception may escape.
template <class F>
int guarded(void* user_data, F&& f) noexcept {
  auto* s = static_cast<Impl*>(user_data);
  if (s->pending) return -1;  // an earlier callback already failed hard
  try {
    return static_cast<int>(std::forward<F>(f)(*s));
  } catch (...) {
    s->pending = std::current_exception();
    return -1;
  }
}

// Residual trampoline. KINSOL's norms use SUNMAX/SUNRsqrt and do not detect NaN
// (a NaN residual can be reported as KIN_INITIAL_GUESS_OK), so every residual
// is scanned here. A non-finite entry is a failed evaluation:
//  - Newton strategies: recoverable (KINSOL halves the step, up to 5 times, or
//    the Krylov solve fails cleanly if it happens inside a DQ J*v), except on
//    the first evaluation of a solve, where there is no step to shorten.
//  - fixed point: unrecoverable; KINSOL 7.9.0's KINFP ignores positive return
//    values and would continue with the NaN iterate. For the same reason a
//    user `recoverable` status is promoted to unrecoverable in that strategy.
int sys_fn(N_Vector u, N_Vector f, void* user_data) {
  return guarded(user_data, [&](Impl& s) {
    const bool first = s.evaluations++ == 0;
    const bool fp = !s.newton();
    s.last_nonfinite = false;
    CallbackStatus st = s.prob.residual(as_const_span(u), as_span(f));
    if (st == CallbackStatus::ok) {
      const auto fs = as_const_span(f);
      for (std::size_t i = 0; i < fs.size(); ++i) {
        if (!std::isfinite(fs[i])) {
          s.last_nonfinite = true;
          s.nonfinite_index = static_cast<index_t>(i);
          ++s.nonfinite_count;
          st = CallbackStatus::recoverable;
          break;
        }
      }
    }
    if (st == CallbackStatus::recoverable && (first || fp)) st = CallbackStatus::unrecoverable;
    return st;
  });
}

int prec_setup_fn(N_Vector uu, N_Vector /*uscale*/, N_Vector fval, N_Vector /*fscale*/,
                  void* user_data) {
  return guarded(user_data, [&](Impl& s) {
    if (s.use_bj) {
      s.bj.set_zero();
      const CallbackStatus st = s.prob.block_jacobian(as_const_span(uu), as_const_span(fval), s.bj);
      if (st != CallbackStatus::ok) return st;
      // Any non-zero return ends KINSol with KIN_LSETUP_FAIL (7.9.0 does not
      // retry a failed setup); the block index is reported in SolveResult.
      return s.bj.factorize() ? CallbackStatus::ok : CallbackStatus::unrecoverable;
    }
    if (s.prob.prec_setup) return s.prob.prec_setup(as_const_span(uu), as_const_span(fval));
    return CallbackStatus::ok;
  });
}

int prec_solve_fn(N_Vector uu, N_Vector /*uscale*/, N_Vector fval, N_Vector /*fscale*/,
                  N_Vector vv, void* user_data) {
  return guarded(user_data, [&](Impl& s) {
    if (s.use_bj) {
      s.bj.solve_in_place(as_span(vv));
      return CallbackStatus::ok;
    }
    return s.prob.prec_solve(as_const_span(uu), as_const_span(fval), as_span(vv));
  });
}

int jtv_fn(N_Vector v, N_Vector jv, N_Vector uu, sunbooleantype* new_uu, void* user_data) {
  return guarded(user_data, [&](Impl& s) {
    const CallbackStatus st = s.prob.jac_times_vec(as_const_span(uu), as_const_span(v),
                                                   as_span(jv), *new_uu != SUNFALSE);
    if (st == CallbackStatus::ok) *new_uu = SUNFALSE;
    return st;
  });
}

std::string flag_name(long flag) {
  char* name = KINGetReturnFlagName(flag);
  std::string s = name != nullptr ? name : "KIN_UNKNOWN";
  std::free(name);  // allocated with malloc by KINSOL
  return s;
}

void check(int flag, const char* call, const Context& ctx) {
  if (flag < 0) {
    std::string msg = std::string("KINSOL setup: ") + call + " returned " + std::to_string(flag);
    if (!ctx.last_error().empty()) msg += " (" + ctx.last_error() + ")";
    throw SolverError(flag, msg);
  }
}

int kin_strategy(Strategy s) {
  switch (s) {
    case Strategy::newton: return KIN_NONE;
    case Strategy::line_search: return KIN_LINESEARCH;
    case Strategy::fixed_point: return KIN_FP;
  }
  return KIN_NONE;
}

void validate(const NonlinearProblem& p, const KinsolOptions& o) {
  const auto n = static_cast<std::size_t>(p.size);
  expects(p.size > 0, "NonlinearProblem: size > 0");
  expects(static_cast<bool>(p.residual), "NonlinearProblem: residual is required");
  const bool bj = static_cast<bool>(p.block_jacobian);
  expects(bj == !p.block_sizes.empty(),
          "NonlinearProblem: block_sizes and block_jacobian must be given together");
  if (bj) {
    const index_t sum = std::accumulate(p.block_sizes.begin(), p.block_sizes.end(), index_t{0});
    expects(sum == p.size, "NonlinearProblem: sum of block_sizes == size");
    expects(!p.prec_setup && !p.prec_solve,
            "NonlinearProblem: block_jacobian and prec_setup/prec_solve are exclusive");
  }
  expects(!p.prec_setup || p.prec_solve, "NonlinearProblem: prec_setup requires prec_solve");
  expects(o.u_scale.empty() || o.u_scale.size() == n, "KinsolOptions: u_scale size");
  expects(o.f_scale.empty() || o.f_scale.size() == n, "KinsolOptions: f_scale size");
  expects(o.constraints.empty() || o.constraints.size() == n, "KinsolOptions: constraints size");
  for (const real c : o.constraints) {
    expects(c == 0.0 || c == 1.0 || c == -1.0 || c == 2.0 || c == -2.0,
            "KinsolOptions: constraint values must be 0, +-1, +-2");
  }
  expects(o.max_iterations > 0, "KinsolOptions: max_iterations > 0");
  if (o.strategy == Strategy::fixed_point) {
    expects(o.constraints.empty(), "KinsolOptions: constraints need a Newton strategy");
    expects(!bj && !p.prec_solve && !p.jac_times_vec,
            "KinsolOptions: fixed_point uses no preconditioner / J*v");
    expects(o.anderson_depth >= 0 && o.anderson_depth < o.max_iterations,
            "KinsolOptions: 0 <= anderson_depth < max_iterations");
    expects(o.anderson_damping > 0.0 && o.anderson_damping <= 1.0,
            "KinsolOptions: anderson_damping in (0,1]");
    expects(o.fixed_point_damping > 0.0 && o.fixed_point_damping <= 1.0,
            "KinsolOptions: fixed_point_damping in (0,1]");
  } else {
    expects(o.krylov_max_dim > 0, "KinsolOptions: krylov_max_dim > 0");
    expects(o.krylov_max_restarts >= 0, "KinsolOptions: krylov_max_restarts >= 0");
    expects(o.max_setup_calls > 0, "KinsolOptions: max_setup_calls > 0");
  }
}

}  // namespace

KinsolSolver::KinsolSolver(Context& ctx, NonlinearProblem problem, KinsolOptions options)
    : impl_(std::make_unique<Impl>()) {
  validate(problem, options);
  Impl& s = *impl_;
  s.ctx = &ctx;
  s.prob = std::move(problem);
  s.opt = std::move(options);
  const KinsolOptions& o = s.opt;
  const index_t n = s.prob.size;
  ctx.clear_last_error();

  s.tmpl = Vector(ctx, n);
  s.u_scale = Vector(ctx, n);
  s.f_scale = Vector(ctx, n);
  if (o.u_scale.empty()) s.u_scale.fill(1.0); else s.u_scale.assign(o.u_scale);
  if (o.f_scale.empty()) s.f_scale.fill(1.0); else s.f_scale.assign(o.f_scale);

  s.kmem = KINCreate(ctx.get());
  if (s.kmem == nullptr) throw SolverError(KIN_MEM_FAIL, "KINCreate failed");
  check(KINInit(s.kmem, sys_fn, s.tmpl.get()), "KINInit", ctx);
  check(KINSetUserData(s.kmem, &s), "KINSetUserData", ctx);
  check(KINSetNumMaxIters(s.kmem, o.max_iterations), "KINSetNumMaxIters", ctx);
  if (o.fnorm_tol > 0) check(KINSetFuncNormTol(s.kmem, o.fnorm_tol), "KINSetFuncNormTol", ctx);
  if (o.scaled_step_tol > 0) {
    check(KINSetScaledStepTol(s.kmem, o.scaled_step_tol), "KINSetScaledStepTol", ctx);
  }
  if (!o.constraints.empty()) {
    s.constraints = Vector(ctx, n);
    s.constraints.assign(o.constraints);
    check(KINSetConstraints(s.kmem, s.constraints.get()), "KINSetConstraints", ctx);
  }

  if (!s.newton()) {
    check(KINSetMAA(s.kmem, o.anderson_depth), "KINSetMAA", ctx);
    if (o.anderson_depth > 0) {
      check(KINSetDampingAA(s.kmem, o.anderson_damping), "KINSetDampingAA", ctx);
      check(KINSetDelayAA(s.kmem, o.anderson_delay), "KINSetDelayAA", ctx);
    }
    check(KINSetDamping(s.kmem, o.fixed_point_damping), "KINSetDamping", ctx);
    return;
  }

  check(KINSetMaxSetupCalls(s.kmem, o.max_setup_calls), "KINSetMaxSetupCalls", ctx);
  // KINSetMaxNewtonStep is set per solve (default depends on u0).
  if (o.eta_constant > 0) {
    check(KINSetEtaForm(s.kmem, KIN_ETACONSTANT), "KINSetEtaForm", ctx);
    check(KINSetEtaConstValue(s.kmem, o.eta_constant), "KINSetEtaConstValue", ctx);
  }

  s.use_bj = static_cast<bool>(s.prob.block_jacobian);
  if (s.use_bj) s.bj = BlockJacobi(s.prob.block_sizes);

  // KINSOL supports right preconditioning only.
  const int pretype = s.has_prec() ? SUN_PREC_RIGHT : SUN_PREC_NONE;
  if (o.krylov == KrylovMethod::spgmr) {
    s.ls = SUNLinSol_SPGMR(s.tmpl.get(), pretype, o.krylov_max_dim, ctx.get());
    if (s.ls == nullptr) throw SolverError(KIN_MEM_FAIL, "SUNLinSol_SPGMR failed");
    if (SUNLinSol_SPGMRSetMaxRestarts(s.ls, o.krylov_max_restarts) != SUN_SUCCESS) {
      throw SolverError(KIN_ILL_INPUT, "SUNLinSol_SPGMRSetMaxRestarts failed");
    }
  } else {
    s.ls = SUNLinSol_SPFGMR(s.tmpl.get(), pretype, o.krylov_max_dim, ctx.get());
    if (s.ls == nullptr) throw SolverError(KIN_MEM_FAIL, "SUNLinSol_SPFGMR failed");
    if (SUNLinSol_SPFGMRSetMaxRestarts(s.ls, o.krylov_max_restarts) != SUN_SUCCESS) {
      throw SolverError(KIN_ILL_INPUT, "SUNLinSol_SPFGMRSetMaxRestarts failed");
    }
  }
  check(KINSetLinearSolver(s.kmem, s.ls, nullptr), "KINSetLinearSolver", ctx);
  if (s.has_prec()) {
    check(KINSetPreconditioner(s.kmem, prec_setup_fn, prec_solve_fn), "KINSetPreconditioner", ctx);
  }
  if (s.prob.jac_times_vec) {
    check(KINSetJacTimesVecFn(s.kmem, jtv_fn), "KINSetJacTimesVecFn", ctx);
  }
}

KinsolSolver::~KinsolSolver() = default;
KinsolSolver::KinsolSolver(KinsolSolver&&) noexcept = default;
KinsolSolver& KinsolSolver::operator=(KinsolSolver&&) noexcept = default;

const NonlinearProblem& KinsolSolver::problem() const noexcept { return impl_->prob; }
const KinsolOptions& KinsolSolver::options() const noexcept { return impl_->opt; }
const BlockJacobi* KinsolSolver::block_preconditioner() const noexcept {
  return impl_->use_bj ? &impl_->bj : nullptr;
}

SolveResult KinsolSolver::solve(std::span<real> u) {
  expects(impl_ != nullptr, "KinsolSolver::solve: moved-from solver");
  Impl& s = *impl_;
  expects(u.size() == static_cast<std::size_t>(s.prob.size), "KinsolSolver::solve: u.size()");
  s.pending = nullptr;
  s.evaluations = 0;
  s.nonfinite_count = 0;
  s.last_nonfinite = false;
  s.nonfinite_index = -1;
  s.ctx->clear_last_error();

  SolveResult r;
  r.fnorm_tol = s.opt.fnorm_tol > 0 ? s.opt.fnorm_tol : std::cbrt(SUN_UNIT_ROUNDOFF);  // KINSOL default

  if (s.newton()) {
    real mx = s.opt.max_newton_step;
    if (mx <= 0) {
      // Wrapper default 1000 * max(||D_u u0||_2, sqrt(n)), see KinsolOptions.
      const auto us = s.u_scale.span();
      real sum = 0;
      for (std::size_t i = 0; i < u.size(); ++i) sum += (us[i] * u[i]) * (us[i] * u[i]);
      mx = 1000.0 * std::max(std::sqrt(sum), std::sqrt(static_cast<real>(u.size())));
      if (!std::isfinite(mx)) mx = 0;  // non-finite u0: leave KINSOL's own default
    }
    check(KINSetMaxNewtonStep(s.kmem, mx), "KINSetMaxNewtonStep", *s.ctx);
  }

  // Zero copy: KINSOL iterates directly on u's storage through a temporary
  // N_Vector header. KINSOL keeps that header as kin_uu after KINSol returns;
  // in SUNDIALS 7.9.0 kin_uu is only dereferenced inside KINSol (the KINGet*
  // functions below read counters and kin_fnorm only), so the dangling pointer
  // is never used. Re-check this when bumping SUNDIALS.
  Vector uv = Vector::wrap(*s.ctx, u);
  r.flag = KINSol(s.kmem, uv.get(), kin_strategy(s.opt.strategy), s.u_scale.get(), s.f_scale.get());

  if (s.pending) {
    std::exception_ptr e = std::exchange(s.pending, nullptr);
    std::rethrow_exception(e);
  }

  SolveStats& st = r.stats;
  KINGetNumNonlinSolvIters(s.kmem, &st.nonlinear_iterations);
  KINGetNumFuncEvals(s.kmem, &st.residual_evaluations);
  KINGetNumBacktrackOps(s.kmem, &st.backtracks);
  KINGetNumBetaCondFails(s.kmem, &st.beta_condition_failures);
  KINGetFuncNorm(s.kmem, &st.fnorm);
  if (s.newton()) {
    KINGetNumLinIters(s.kmem, &st.linear_iterations);
    KINGetNumLinFuncEvals(s.kmem, &st.linear_residual_evaluations);
    KINGetNumLinConvFails(s.kmem, &st.linear_convergence_failures);
    KINGetNumPrecEvals(s.kmem, &st.preconditioner_setups);
    KINGetNumPrecSolves(s.kmem, &st.preconditioner_solves);
    KINGetNumJtimesEvals(s.kmem, &st.jac_times_vec_evaluations);
  }
  st.nonfinite_residuals = s.nonfinite_count;
  if (s.use_bj) r.failed_block = s.bj.failed_block();

  // Classification. KIN_STEP_LT_STPTOL counts as converged only if the
  // residual meets the tolerance; the L2 norm bounds the max norm used by
  // KINSOL's own test from above, so this is conservative.
  const bool finite = std::isfinite(st.fnorm);
  std::string detail;
  if (r.flag == KIN_SUCCESS || r.flag == KIN_INITIAL_GUESS_OK) {
    r.status = finite ? SolveStatus::converged : SolveStatus::nonfinite_residual;
  } else if (r.flag == KIN_STEP_LT_STPTOL) {
    r.status = !finite                 ? SolveStatus::nonfinite_residual
               : st.fnorm <= r.fnorm_tol ? SolveStatus::converged
                                         : SolveStatus::stalled;
  } else if (s.last_nonfinite || !finite) {
    r.status = SolveStatus::nonfinite_residual;
  } else if (r.flag == KIN_LSETUP_FAIL) {
    r.status = SolveStatus::preconditioner_failed;
  } else {
    r.status = SolveStatus::failed;
  }
  if (r.status == SolveStatus::nonfinite_residual && s.nonfinite_index >= 0) {
    detail = "non-finite residual component " + std::to_string(s.nonfinite_index) + " (" +
             std::to_string(s.nonfinite_count) + " evaluation(s) rejected)";
  } else if (r.status == SolveStatus::preconditioner_failed && r.failed_block >= 0) {
    detail = "singular element block " + std::to_string(r.failed_block);
  } else if (r.status == SolveStatus::stalled) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "%.3e > fnorm_tol = %.3e", st.fnorm, r.fnorm_tol);
    detail = std::string("scaled step below scaled_step_tol with ||f_scale F||_2 = ") + buf;
  }
  if (r.status == SolveStatus::nonfinite_residual) r.nonfinite_index = s.nonfinite_index;

  r.message = std::string(to_string(r.status)) + " [" + flag_name(r.flag) + "]";
  if (!detail.empty()) r.message += ": " + detail;
  if (r.flag < 0 && !s.ctx->last_error().empty()) r.message += "; " + s.ctx->last_error();
  return r;
}

const char* to_string(SolveStatus s) noexcept {
  switch (s) {
    case SolveStatus::converged: return "converged";
    case SolveStatus::stalled: return "stalled";
    case SolveStatus::nonfinite_residual: return "nonfinite_residual";
    case SolveStatus::preconditioner_failed: return "preconditioner_failed";
    case SolveStatus::failed: return "failed";
  }
  return "unknown";
}

void SolveResult::throw_if_failed() const {
  if (!converged()) throw SolverError(flag, "KINSOL did not converge: " + message);
}

}  // namespace stdg::solver
