// KINSOL wrapper. Owner: WP L0-C.
//
// C boundary rule: every callback handed to SUNDIALS is a non-throwing
// trampoline. A C++ exception from user code is stored in Impl::pending, the
// trampoline returns an unrecoverable flag (< 0) so that KINSol unwinds through
// its own C code normally, and KinsolSolver::solve rethrows the exception after
// KINSol has returned.

#include "stdg/solver/kinsol_solver.hpp"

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

int sys_fn(N_Vector u, N_Vector f, void* user_data) {
  return guarded(user_data, [&](Impl& s) { return s.prob.residual(as_const_span(u), as_span(f)); });
}

int prec_setup_fn(N_Vector uu, N_Vector /*uscale*/, N_Vector fval, N_Vector /*fscale*/,
                  void* user_data) {
  return guarded(user_data, [&](Impl& s) {
    if (s.use_bj) {
      s.bj.set_zero();
      const CallbackStatus st = s.prob.block_jacobian(as_const_span(uu), as_const_span(fval), s.bj);
      if (st != CallbackStatus::ok) return st;
      return s.bj.factorize() ? CallbackStatus::ok : CallbackStatus::recoverable;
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
  if (o.max_newton_step > 0) {
    check(KINSetMaxNewtonStep(s.kmem, o.max_newton_step), "KINSetMaxNewtonStep", ctx);
  }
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
  s.ctx->clear_last_error();

  Vector uv = Vector::wrap(*s.ctx, u);  // zero copy: KINSOL iterates on u's storage
  SolveResult r;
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

  r.message = flag_name(r.flag);
  if (r.flag < 0 && !s.ctx->last_error().empty()) r.message += ": " + s.ctx->last_error();
  return r;
}

void SolveResult::throw_if_failed() const {
  if (!converged()) throw SolverError(flag, "KINSOL did not converge: " + message);
}

}  // namespace stdg::solver
